"""Compare both ensembles with the test scores printed by Huot et al. (2022), Table II.

Our AP sums steps. Their persistence AUC-PR is only reached with the interpolated
estimate (Davis and Goadrich, 2006) on 200 thresholds, the default of tf.keras.metrics.AUC.
Precision and recall of persistence check that both studies count the same pixels.
"""

import argparse
import json
from functools import partial

import numpy as np

from src.paper_benchmark import PAPER

from . import context_control as context
from . import official_test as source

JSON = context.spatial.cs.OUT / "huot_comparison.json"


def interpolated(p, fire, n=200):
    """Area under the PR curve with linear interpolation of the counts."""
    cuts = np.r_[-1e-7, np.arange(1, n-1)/(n-1), 1+1e-7]
    tp, fp = (len(v) - np.searchsorted(v, cuts, "right")
              for v in (np.sort(p[fire].astype(float)), np.sort(p[~fire].astype(float))))
    alerts = tp + fp
    area = 0.
    for i in range(n-1):
        change = alerts[i] - alerts[i+1]
        if change > 0:
            slope = (tp[i]-tp[i+1])/change
            offset = tp[i+1] - slope*alerts[i+1]
            ratio = np.log(alerts[i]/alerts[i+1]) if alerts[i+1] else 0.
            area += slope*(tp[i]-tp[i+1] + offset*ratio)
    return float(area/fire.sum())


def build():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = np.load(context.DATA/"test_x.npy", mmap_mode="r")
    y = np.load(context.DATA/"test_y.npy")
    m = y != -1
    fire = y[m] == 1
    today = np.array(x[:, context.FIRE])[m] == 1
    out = {"persistence": dict(auc_pr=interpolated(today.astype(np.float32), fire),
                               precision=float(fire[today].mean()), recall=float(today[fire].mean()))}
    for model in (source.UNET, source.TRIO):
        if model == source.UNET:
            release, nets = context.network(context.PACKAGE, device)
            run = partial(context.score, nets, device=device)
        else:
            release, nets = context.ensemble(context.ENSEMBLE, device)
            run = partial(context.score, nets, device=device, batch=32, mixed=False)
        stats = release.load_stats(context.DATA)
        p = run(np.stack([context.prepare(release, stats, t) for t in x]))[m]
        out[model] = dict(auc_pr=interpolated(p, fire), step_ap=source.ap(p, fire))
    return dict(thresholds=200, scores=out)


def audit(data):
    ours, theirs = data["scores"]["persistence"], PAPER["persistence"]
    source.require(all(abs(ours[k]-theirs[k]) < .00051 for k in theirs), "Persistence does not match Huot et al.")
    record = source.load()["models"]
    for model in (source.UNET, source.TRIO):
        s = data["scores"][model]
        source.require(abs(s["step_ap"]-record[model]["groups"]["overall"]["ap"]) < 1e-4
                       and abs(s["auc_pr"]-s["step_ap"]) < 1e-3, "Test map not reproduced")


def load():
    data = json.loads(JSON.read_bytes())
    audit(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Score the test tiles again from the weights")
    if parser.parse_args().run:
        result = build()
        audit(result)
        JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    for name, s in load()["scores"].items():
        print(name, {k: round(v, 5) for k, v in s.items()})
