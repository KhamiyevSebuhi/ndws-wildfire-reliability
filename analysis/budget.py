"""Compare validation rankings at equal pooled alert budgets."""

import argparse
import math
from pathlib import Path

import numpy as np

from src.metrics import scores_from_counts
from .inputs import load_prediction, load_validation
from .reliability import partition, validate, write_csv
from .strata import make_strata

RUNS = ("logreg_nbr", *(f"phase4_unet_focal_fp32_seed{s}" for s in (42, 43, 44)))


def boundary(scores, budget):
    """Allocate exactly budget * N alerts, sharing the remainder across ties."""
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Expected a nonempty vector of finite observed scores")
    if not 0 < budget <= 1:
        raise ValueError("Expected an alert fraction in (0, 1]")
    mass = budget * scores.size
    k = scores.size - math.ceil(mass)
    cutoff = float(np.partition(scores, k)[k])
    above = int(np.count_nonzero(scores > cutoff))
    tied = int(np.count_nonzero(scores == cutoff))
    return cutoff, tied, (mass - above) / tied


def budget_rows(scores, target, prev, masks, budget, reserve=0.):
    """Rank all observed pixels once. All groups inherit that same allocation.

    Precision, recall and F1 are ratios of expected counts under uniform ties.
    An optional floor gives outer, distant candidates a share of the same total.
    The assessment score distribution is used, so this is a ranking diagnostic.
    """
    scores = validate(scores, target, prev).astype(np.float64, copy=False)
    valid = target != -1
    cutoff, tied, weight = boundary(scores[valid], budget)
    above, equal = scores > cutoff, scores == cutoff

    new = valid & (prev == 0)
    far = new & masks["distance/over_5px"]
    groups = {"overall": valid, "new_fire": new, "distance/over_5px": far}
    for zone in ("location/center", "location/outside"):
        groups[zone] = new & masks[zone]
        groups[f"{zone}/over_5px"] = far & masks[zone]

    if not 0 <= reserve < 1:
        raise ValueError("Invalid reserve fraction")
    priority = groups["location/outside/over_5px"]
    allocation = [(above, equal, weight)]
    required = budget * valid.sum() * reserve
    observed = np.count_nonzero(priority & above) + weight * np.count_nonzero(priority & equal)
    if observed < required:
        if required > priority.sum():
            raise ValueError("Reserve exceeds available candidates")
        allocation = []
        for area, mass in ((priority, required), (valid & ~priority, budget * valid.sum() - required)):
            cut, _, share = boundary(scores[area], mass / area.sum())
            allocation.append((area & (scores > cut), area & (scores == cut), share))
        cutoff, tied, weight = None, None, None  # No single pooled cutoff.

    def alerts(mask):
        return sum(int(np.count_nonzero(mask & high)) + share * int(np.count_nonzero(mask & tie))
                   for high, tie, share in allocation)

    rows = []
    for group, mask in groups.items():
        positive = mask & (target == 1)
        fires = int(positive.sum())
        tp = alerts(positive)
        fp = alerts(mask & (target == 0))
        fn = fires - tp
        rows.append(dict(budget=budget, group=group, cutoff=cutoff, pooled_ties=tied,
                         tie_weight=weight, pixels=int(mask.sum()), fires=fires,
                         alerts=tp + fp, tp=tp, fp=fp, fn=fn, **scores_from_counts(tp, fp, fn)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--handoff", type=Path, default=Path("handoff"))
    parser.add_argument("--out", type=Path, default=Path("results/reliability/study"))
    args = parser.parse_args()
    previous, y, manifest = load_validation(args.data)
    _, assess = partition(len(y))
    target, prev = y[assess], previous[assess]
    masks, _ = make_strata(args.data, assess, prev, target)
    rows = []
    for name in RUNS:
        baseline = name == "logreg_nbr"
        folder = args.handoff / ("baselines" if baseline else "validation_v2")
        p, _ = load_prediction(folder, name, manifest, "baseline" if baseline else "handoff")
        scores = validate(p, y, previous)[assess]
        for budget in (.01, .02):
            for row in budget_rows(scores, target, prev, masks, budget):
                rows.append(dict(run_id=name, **row))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "budget.csv", rows)


if __name__ == "__main__":
    main()
