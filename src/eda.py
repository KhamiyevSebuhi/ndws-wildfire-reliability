"""Exploratory data analysis -> figures and tables for the report.

    python -m src.eda

Writes
    report/figures/eda_class_balance.png     fire / no-fire / unknown share per split
    report/figures/eda_channel_hist.png      histogram of each raw input channel (train)
    report/figures/eda_samples.png           all 12 channels + target for 4 train tiles
    report/figures/eda_fire_dynamics.png     how tomorrow's fire relates to today's fire (train)
    report/figures/eda_fire_size.png         burning pixels per tile, today vs tomorrow (train)
    results/eda_stats.json, results/eda_tables.md
    report/generated/dataset_stats.tex       LaTeX macros so the report numbers always match the data
Only label counts are read from val/test; every distribution plot uses train only.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .constants import INPUT_CHANNELS, PREV_FIRE_IDX, SPLITS
from .data import load_split

PRETTY = {"elevation": "Elevation (m)", "th": "Wind direction (deg)", "vs": "Wind speed (m/s)",
          "tmmn": "Min temp (K)", "tmmx": "Max temp (K)", "sph": "Humidity (kg/kg)",
          "pr": "Precipitation (mm)", "pdsi": "Drought index (PDSI)", "NDVI": "NDVI",
          "population": "Population density", "erc": "Energy release comp.",
          "PrevFireMask": "Fire today", "FireMask": "Fire tomorrow"}
COLORS = {"fire": "#d9480f", "nofire": "#adb5bd", "unknown": "#4c6ef5"}


def dilate(mask):
    """3x3 binary dilation of (N, H, W) masks."""
    p = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(mask)
    for dr in range(3):
        for dc in range(3):
            out |= p[:, dr:dr + mask.shape[1], dc:dc + mask.shape[2]]
    return out


def split_counts(data_dir):
    res = {}
    for s in SPLITS:
        _, y = load_split(s, data_dir)
        yy = np.asarray(y)
        n = yy.size
        res[s] = {"tiles": int(len(yy)), "fire": int((yy == 1).sum()), "nofire": int((yy == 0).sum()),
                  "unknown": int((yy == -1).sum()), "pixels": int(n),
                  "tiles_with_fire": int(((yy == 1).reshape(len(yy), -1).any(1)).sum())}
        res[s]["fire_pct_valid"] = 100 * res[s]["fire"] / max(res[s]["fire"] + res[s]["nofire"], 1)
        res[s]["unknown_pct"] = 100 * res[s]["unknown"] / n
    return res


def fig_class_balance(counts, path):
    # Fire is ~1% of pixels, so a stacked 0-100% bar hides it: plot the small shares directly.
    fig, ax = plt.subplots(figsize=(6, 3.2))
    xs, w = np.arange(len(SPLITS)), 0.38
    fire = [counts[s]["fire_pct_valid"] for s in SPLITS]
    unk = [counts[s]["unknown_pct"] for s in SPLITS]
    b1 = ax.bar(xs - w / 2, fire, w, color=COLORS["fire"], label="Fire (% of valid pixels)")
    b2 = ax.bar(xs + w / 2, unk, w, color=COLORS["unknown"], label="Unknown label -1 (% of all pixels)")
    ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(xs, [f"{s}\n({counts[s]['tiles']:,} tiles)" for s in SPLITS])
    ax.set_ylabel("% of pixels"); ax.set_ylim(0, max(fire + unk) * 1.3)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("Class balance per split (the rest is 'no fire')")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_channel_hist(x, path, rng):
    idx = np.sort(rng.choice(len(x), size=min(1000, len(x)), replace=False))
    xs = np.asarray(x[idx])
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5))
    for c, ax in enumerate(axes.flat):
        v = xs[:, c].ravel(); v = v[~np.isnan(v)]
        if c == PREV_FIRE_IDX:
            vals, cnt = np.unique(v, return_counts=True)
            ax.bar([str(int(q)) for q in vals], cnt, color=COLORS["fire"])
        else:
            lo, hi = np.percentile(v, [0.1, 99.9])
            ax.hist(v[(v >= lo) & (v <= hi)], bins=60, color="#495057")
        ax.set_yscale("log"); ax.set_title(PRETTY[INPUT_CHANNELS[c]], fontsize=9)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(labelsize=7, which="both")
    fig.suptitle(f"Raw input channels (train, {len(idx)} tiles; central 99.8% of values, log count)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def pick_samples(x, y, k=4):
    prev = np.asarray(x[:, PREV_FIRE_IDX]) == 1
    nxt = np.asarray(y) == 1
    score = prev.reshape(len(y), -1).sum(1) + nxt.reshape(len(y), -1).sum(1)
    good = np.flatnonzero((prev.reshape(len(y), -1).any(1)) & (nxt.reshape(len(y), -1).any(1)))
    if len(good) < k:
        good = np.argsort(-score)
    good = good[np.argsort(-score[good])]
    return np.sort(good[np.linspace(0, len(good) - 1, k).astype(int)]) if len(good) >= k else good[:k]


def fig_samples(x, y, path):
    idx = pick_samples(x, y)
    names = INPUT_CHANNELS + ["FireMask"]
    fig, axes = plt.subplots(len(idx), len(names), figsize=(len(names) * 1.3, len(idx) * 1.45))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        for c, name in enumerate(names):
            ax = axes[r, c]
            img = np.asarray(y[i]) if name == "FireMask" else np.asarray(x[i, c])
            if name in ("FireMask", "PrevFireMask"):
                ax.imshow(img, cmap=matplotlib.colors.ListedColormap([COLORS["unknown"], "#f1f3f5", COLORS["fire"]]),
                          vmin=-1, vmax=1, interpolation="nearest")
            else:
                lo, hi = np.nanpercentile(img, [1, 99])
                ax.imshow(img, cmap="viridis", vmin=lo, vmax=hi if hi > lo else lo + 1e-6)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(PRETTY[name], fontsize=6)
        axes[r, 0].set_ylabel(f"tile {i}", fontsize=7)
    fig.suptitle("Example train tiles (fire: orange, unknown: blue)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fire_dynamics(x, y):
    """Classify tomorrow's fire pixels: already burning / adjacent to today's fire / new (far)."""
    cont = adj = new = 0
    gone = today_total = 0
    per_tile_today, per_tile_tomorrow = [], []
    for s in range(0, len(y), 1000):
        prev = np.asarray(x[s:s + 1000, PREV_FIRE_IDX]) == 1
        yy = np.asarray(y[s:s + 1000]); nxt = yy == 1; valid = yy != -1
        near = dilate(prev)
        cont += int((nxt & prev).sum()); adj += int((nxt & near & ~prev).sum()); new += int((nxt & ~near).sum())
        gone += int((prev & ~nxt & valid).sum()); today_total += int((prev & valid).sum())
        per_tile_today.append(prev.reshape(len(prev), -1).sum(1)); per_tile_tomorrow.append(nxt.reshape(len(nxt), -1).sum(1))
    tot = max(cont + adj + new, 1)
    return ({"tomorrow_fire_px": cont + adj + new, "continued_pct": 100 * cont / tot,
             "adjacent_pct": 100 * adj / tot, "new_far_pct": 100 * new / tot,
             "today_fire_extinguished_pct": 100 * gone / max(today_total, 1)},
            np.concatenate(per_tile_today), np.concatenate(per_tile_tomorrow))


def fig_dynamics(dyn, path):
    fig, ax = plt.subplots(figsize=(6, 2.8))
    parts = [("continued_pct", "Burning today too", COLORS["fire"]), ("adjacent_pct", "Next to today's fire", "#f59f00"),
             ("new_far_pct", "New / far from today's fire", "#7048e8")]
    ys = np.arange(len(parts))[::-1]
    for y_, (k, lab, col) in zip(ys, parts):
        ax.barh(y_, dyn[k], color=col)
        ax.text(dyn[k] + 1, y_, f"{dyn[k]:.1f}%", va="center", fontsize=8)
    ax.set_yticks(ys, [p[1] for p in parts], fontsize=8)
    ax.set_xlim(0, 110); ax.set_xlabel("% of tomorrow's fire pixels (train)")
    ax.set_title(f"Where does tomorrow's fire come from?\n"
                 f"({dyn['today_fire_extinguished_pct']:.1f}% of today's fire pixels are out tomorrow)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_fire_size(today, tomorrow, path):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.r_[0, np.unique(np.logspace(0, np.log10(4097), 30).astype(int))]
    ax.hist(today, bins=bins, histtype="step", lw=1.5, color="#495057", label="today")
    ax.hist(tomorrow, bins=bins, histtype="step", lw=1.5, color=COLORS["fire"], label="tomorrow")
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("log")
    ax.set_xlabel("burning pixels per tile (km$^2$)"); ax.set_ylabel("tiles"); ax.legend(frameon=False)
    ax.set_title("Fire size per tile (train)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def write_outputs(counts, dyn, results_dir, gen_dir):
    results_dir.mkdir(parents=True, exist_ok=True); gen_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "eda_stats.json").write_text(json.dumps({"splits": counts, "fire_dynamics_train": dyn}, indent=2))
    md = ["| Split | Tiles | Tiles with fire (t+1) | Fire % of valid px | Unknown % |", "|---|---|---|---|---|"]
    md += [f"| {s} | {c['tiles']} | {c['tiles_with_fire']} | {c['fire_pct_valid']:.2f} | {c['unknown_pct']:.2f} |" for s, c in counts.items()]
    md += ["", "Tomorrow's fire pixels (train): " + ", ".join(f"{k} = {v:.2f}" for k, v in dyn.items())]
    (results_dir / "eda_tables.md").write_text("\n".join(md) + "\n")
    total = sum(c["tiles"] for c in counts.values())
    macros = {
        "NTotal": f"{total:,}", "NTrain": f"{counts['train']['tiles']:,}", "NVal": f"{counts['val']['tiles']:,}",
        "NTest": f"{counts['test']['tiles']:,}",
        "FirePctTrain": f"{counts['train']['fire_pct_valid']:.2f}", "UnknownPctTrain": f"{counts['train']['unknown_pct']:.2f}",
        "ContinuedPct": f"{dyn['continued_pct']:.1f}", "AdjacentPct": f"{dyn['adjacent_pct']:.1f}",
        "NewFarPct": f"{dyn['new_far_pct']:.1f}", "ExtinguishedPct": f"{dyn['today_fire_extinguished_pct']:.1f}",
    }
    tex = ["% Auto-generated by src/eda.py - do not edit by hand."]
    tex += [f"\\newcommand{{\\{k}}}{{{v.replace(',', '{,}')}}}" for k, v in macros.items()]
    (gen_dir / "dataset_stats.tex").write_text("\n".join(tex) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--fig-dir", default="report/figures")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--gen-dir", default="report/generated")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    fig_dir = Path(a.fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    counts = split_counts(a.data_dir)
    x, y = load_split("train", a.data_dir)
    fig_class_balance(counts, fig_dir / "eda_class_balance.png")
    fig_channel_hist(x, fig_dir / "eda_channel_hist.png", rng)
    fig_samples(x, y, fig_dir / "eda_samples.png")
    dyn, today, tomorrow = fire_dynamics(x, y)
    fig_dynamics(dyn, fig_dir / "eda_fire_dynamics.png")
    fig_fire_size(today, tomorrow, fig_dir / "eda_fire_size.png")
    write_outputs(counts, dyn, Path(a.results_dir), Path(a.gen_dir))
    print((Path(a.results_dir) / "eda_tables.md").read_text())
    print(f"[eda] figures -> {fig_dir}")


if __name__ == "__main__":
    main()
