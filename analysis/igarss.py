"""Figures of the four-page IGARSS paper, drawn at print size with text of at least 10 points, and its table rows.

--example scores the two test tiles of Fig. 1 with the four-model ensemble (GPU, original data) and saves them.
The pair is chosen by a rule: it has the most new fire pixels that this ensemble detects in the central view only.
--write DIR draws the figures from saved records and needs matplotlib and Times New Roman.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from . import context_control as context
from . import offcenter
from . import official_test as source
from . import padding_control as padding
from . import spatial_study as spatial
from . import today_center, window_average

JSON = spatial.cs.OUT / "igarss_example.json"
WIDTH = 3.38
BLUE, ORANGE = "#2256C7", "#C23B00"


def example():
    raw = np.load(context.DATA/"test_x.npy", mmap_mode="r")
    y, prev = np.load(context.DATA/"test_y.npy"), np.array(raw[:, context.FIRE])
    cut = source.load()["models"][source.TRIO]["fit"]["threshold"]
    release, nets = context.ensemble(context.ENSEMBLE, "cuda")
    stats, score = release.load_stats(context.DATA), partial(context.score, nets, device="cuda", batch=32, mixed=False)
    best = None
    for left, right, changed, center in spatial.geometry(raw)[1][1]:
        keep = changed & (prev[left] == 0) & (prev[right] == 0) & (y[left] != -1)
        if not (keep & (y[left] == 1)).any():
            continue
        tiles = [left[0], right[0]]
        p = score(np.stack([context.prepare(release, stats, raw[t]) for t in tiles]))
        a, b = p[0][left[1:]] >= cut, p[1][right[1:]] >= cut
        fire = keep & (y[left] == 1)
        inner, outer = np.where(center, a, b) & fire, np.where(center, b, a) & fire
        n = int((inner & ~outer).sum())
        if best is None or n > best["center_only"]:
            best = dict(center_only=n, positives=int(fire.sum()), center=int(inner.sum()), outer=int(outer.sum()),
                        cutoff=cut, tiles=[int(t) for t in tiles],
                        corner=[[s.start for s in left[1:]], [s.start for s in right[1:]]], shape=list(fire.shape),
                        matched=np.where(fire, 1, 0).tolist(), scores=[np.round(q.astype(float), 3).tolist() for q in p])
    return best


def style():
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42, "axes.linewidth": .6,
                         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman"})
    return plt


def views(d, path):
    """One pair of tiles on a common map. Each panel is one tile, the same fires are outlined in both."""
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.87))
    fire = np.array(d["matched"], bool)
    for k, ax in enumerate(axes):
        p, full = np.array(d["scores"][k]), np.zeros((64, 64), bool)
        r, c = d["corner"][k]
        full[r:r+fire.shape[0], c:c+fire.shape[1]] = fire
        ax.imshow(p, cmap="Greys", vmin=0, vmax=1.1, interpolation="nearest")
        hit = p >= d["cutoff"]
        for mask, color in ((full & ~hit, BLUE), (full & hit, ORANGE)):
            i, j = np.nonzero(mask)
            if color == ORANGE:
                ax.scatter(j, i, s=9, marker="s", linewidths=0, color="white")
            ax.scatter(j, i, s=3.6 if color == ORANGE else 5.5, marker="s" if color == ORANGE else "o",
                       linewidths=0 if color == ORANGE else .7, edgecolors=color, facecolors=color if color == ORANGE else "white")
        ax.add_patch(plt.Rectangle((15.5, 15.5), 32, 32, fill=False, lw=.8, ls=(0, (4, 2)), ec="black"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(("First tile", "Second tile")[k], fontsize=10, pad=3)
    for x, name, look in ((3, "detected", dict(marker="s", s=14, color=ORANGE, linewidths=0)),
                          (35, "missed", dict(marker="o", s=14, facecolors="white", edgecolors=BLUE, linewidths=.9))):
        axes[1].scatter([x], [57], **look)
        axes[1].text(x+3, 57, name, fontsize=10, va="center_baseline")
    fig.subplots_adjust(left=.005, right=.995, top=.9, bottom=.005, wspace=.04)
    fig.savefig(path, dpi=600, metadata={"CreationDate": None})
    plt.close(fig)


def grid(path):
    """Recall on all new test fires by position in the tile, one cell per 8x8 block."""
    plt = style()
    d = spatial.load()["positions"]["grid"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.87))
    for ax, model, name in zip(axes, (source.UNET, source.TRIO), ("Proximity ensemble", "Four-model ensemble")):
        v = 100*np.array(d[model])/np.array(d["positives"])
        ax.imshow(v, cmap="YlOrRd", vmin=0, vmax=75,          # lightness falls steadily, so it also prints in gray
                   interpolation="nearest")
        for (i, j), x in np.ndenumerate(v):
            ax.text(j, i, f"{x:.0f}", ha="center", va="center", fontsize=10, color="white" if x > 55 else "black")
        ax.add_patch(plt.Rectangle((1.5, 1.5), 4, 4, fill=False, lw=1, ec="black"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=10, pad=3)
    fig.subplots_adjust(left=.005, right=.995, top=.9, bottom=.005, wspace=.04)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def conditions():
    """Recall (%) in the central and outer view. The last two inputs keep the original number of new-fire alerts."""
    out = []
    for model, name, color in ((source.UNET, "Proximity ensemble", BLUE), (source.TRIO, "Four-model ensemble", ORANGE)):
        d = context.load(model)["test"]
        rows = dict(Original=d["conditions"]["released"])
        rows["Shared area"] = d["conditions"]["shared_only"]
        rows["Canvas"] = d["equal_alerts"]["released_canvas"]
        rows["Repeat edge"] = padding.load()[model]["test"]["modes"]["replicate"]["equal_alerts"]
        out.append((name, color, [(k, *(100*m[v]/d["positives"] for v in ("center_tp", "outer_tp"))) for k, m in rows.items()]))
    return out


def signed(v, places):
    return f"{round(v, places)+0:.{places}f}".replace("-", "\u2212")


def span(ci, places):
    return "["+", ".join(signed(v, places) for v in ci)+"]"


def tables():
    """Rows of both tables as TeX."""
    from . import segformer_training, shift_training
    first, second = [], []
    names = dict(tile="Full tile", shift="Shift", crop="Crop")
    moved, near, today = offcenter.load()["windows"], window_average.load()["test"], today_center.load()["test"]
    for kind, title, module in (("unet", "U-Net", shift_training), ("segformer", "SegFormer-B0", segformer_training)):
        for rows, width in ((first, 5), (second, 6)):
            rows += ["\\midrule"]*bool(rows)+[f"\\multicolumn{{{width}}}{{@{{}}l}}{{\\textit{{{title}}}}}\\\\"]
        for arm, m in module.load()["ensembles"]["test"].items():
            q = m["equal_alerts"]
            a, b = (100*q[k]/2691 for k in ("center_tp", "outer_tp"))
            first.append(f"{names[arm]} & {m['ap']:.3f} & {a:.1f} & {b:.1f} & {signed(a-b, 1)} {span([100*x for x in q['gap_ci']], 1)}\\\\")
        for key, label in (("tile", "Original"), ("shift", "Shifted"), ("quarter", "Quarters"), ("away", "Fire away"),
                           ("today", "Today, 64"), ("today32", "Today, 32")):
            late = key.startswith("today")
            m = today[kind][key] if late else moved[kind]["test"][key]
            far = (m["distance"] if late else near["distance"][key])["ap"]
            avg = near["average"][kind].get(key)
            second.append(f"{label} & {far:.3f} & {m['ap']['tile']:.3f} & {format(avg['tile']['ap'], '.3f') if avg else '--'} & "
                          f"{m['ap']['crop']:.3f} & {span(m['ap_change_ci']['crop'], 3)}\\\\")
    return "".join(f"\\newcommand{{\\rows{n}}}{{%\n"+"\n".join(r)+"\n}\n" for n, r in (("Training", first), ("Inputs", second)))


def gaps(data, path):
    plt = style()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.35))
    at = 0
    ticks, names = [], []
    for title, color, lines in data:
        ax.text(-1, at, title, fontsize=10, fontweight="bold", color=color, va="center_baseline", ha="left",
                bbox=dict(fc="white", ec="none", pad=1))
        at += 1
        for name, center, outer in lines:
            ax.plot([outer, center], [at, at], color=color, lw=1.3, zorder=1)
            ax.scatter([center], [at], s=26, color=color, zorder=3)
            ax.scatter([outer], [at], s=26, facecolors="white", edgecolors=color, linewidths=1.1, zorder=2)
            ax.text(59, at, f"{center-outer:.1f}".replace("-", "\u2212"), ha="right", va="center_baseline", fontsize=10)
            ticks.append(at)
            names.append(name)
            at += 1
    for x, name, face in ((31, "outer", "white"), (41.5, "central", "black")):
        ax.scatter([x], [0], s=26, facecolors=face, edgecolors="black", linewidths=1.1, zorder=3)
        ax.text(x+1.5, 0, name, fontsize=10, va="center_baseline", bbox=dict(fc="white", ec="none", pad=1))
    ax.text(59, 0, "Gap", ha="right", va="center_baseline", fontsize=10)
    ax.set_yticks(ticks, names, fontsize=10)
    ax.set_ylim(at-.4, -.7)
    ax.set_xlim(-1, 60)
    ax.set_xticks(range(0, 51, 10))
    ax.set_xlabel("Recall (%)", fontsize=10, labelpad=1)
    ax.tick_params(length=2, width=.6, pad=2)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#D5D5D5", lw=.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.235, right=.995, top=.995, bottom=.155)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if args.example:
        JSON.write_text(json.dumps(example()) + "\n", encoding="utf8", newline="\n")
    d = json.loads(JSON.read_bytes())
    print({k: v for k, v in d.items() if k not in ("matched", "scores")})
    if args.write:
        views(d, args.write/"views.pdf")
        grid(args.write/"grid.pdf")
        gaps(conditions(), args.write/"gaps.pdf")
        (args.write/"tables.tex").write_text(tables(), encoding="utf8", newline="\n")
