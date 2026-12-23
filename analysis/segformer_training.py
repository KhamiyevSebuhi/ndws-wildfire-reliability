"""Does the result of shift_training hold for a transformer?

SegFormer-B0 with the pinned ImageNet encoder is trained on NDWS alone in the same three arms:
full tiles, shifts of up to 32 cells and random 32x32 crops. It reads the 12 normalized channels
and never sees the distance layer. Optimizer, learning rate, batch size and focal loss are those
of the SegFormer member of the four-model ensemble. Windows, seeds, epochs, epoch choice, cutoffs
and evaluation are those of shift_training.

Fixed before training: seeds 43 to 45, 15 epochs, batch 32, the epoch with the best AP-new on the
1,252 selection tiles, one cutoff per arm from the 789 screened tiles, the three-seed mean as the
predictor of an arm, and recall at equal new-fire alerts as the main comparison.
"checks" repeats those of retraining_checks and was added after the first evaluation.
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np

from . import context_control as context
from . import official_test as source
from . import retraining_checks
from . import shift_training as unet
from . import spatial_study as spatial
from .inputs import ROOT

JSON = spatial.cs.OUT / "segformer_training.json"
RUNS = ROOT / "handoff/segformer_training"
BATCH = 32


def network(pretrained=False):
    """The project's SegFormer behind a slice that removes the distance layer."""
    from torch import nn
    from src.models.segformer import MIT_B0_CACHE, SegFormerB0

    class Twelve(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = SegFormerB0(imagenet_path=ROOT/MIT_B0_CACHE if pretrained else None)

        def forward(self, x):
            return self.net(x[:, :12])
    return Twelve()


def train(epochs=unet.EPOCHS, steps=None, pretrained=True, save=True, part=(0, 1)):
    import torch
    from src.train import masked_focal
    data = unet.recipe()[0]
    pack, val = unet.load_train(data, torch.device("cuda")), unet.tiles(data, "val")
    RUNS.mkdir(parents=True, exist_ok=True)
    todo = [(arm, seed) for seed in (unet.SEEDS if save else (0,)) for arm in unet.ARMS]
    for arm, seed in todo[part[0]::part[1]]:
        name = RUNS/f"{arm}_{seed}"
        if save and name.with_suffix(".json").exists():
            continue
        log, state = unet.fit(arm, seed, pack, val, epochs, steps, partial(network, pretrained), masked_focal, BATCH)
        if save:
            torch.save(state, name.with_suffix(".pt"))
            name.with_suffix(".json").write_text(json.dumps(log, indent=1))
    print("GPU peak", torch.cuda.max_memory_allocated()/1e9)


def networks():
    import torch
    nets = {}
    for arm in unet.ARMS:
        nets[arm] = []
        for seed in unet.SEEDS:
            net = network()
            net.load_state_dict(torch.load(RUNS/f"{arm}_{seed}.pt", map_location="cpu", weights_only=True))
            nets[arm].append(net.cuda().eval())
    return nets


def evaluate():
    data, nets = unet.recipe()[0], networks()
    names = [f"{a}_{s}" for a in unet.ARMS for s in unet.SEEDS]
    x, _, y = unet.tiles(data, "val")
    raw = np.load(context.DATA/"val_x.npy", mmap_mode="r")
    result = dict(protocol=dict(arms=unet.ARMS, seeds=unet.SEEDS, epochs=unet.EPOCHS, batch=BATCH),
                  runs=[json.loads((RUNS/f"{n}.json").read_text()) for n in names],
                  weights={n: context.digest(RUNS/f"{n}.pt") for n in names})
    single = {f"{arm}_{seed}": [net] for arm in unet.ARMS for seed, net in zip(unet.SEEDS, nets[arm])}
    for title, group in (("ensembles", nets), ("single", single)):
        runs = {k: partial(context.score, n, device="cuda", batch=64) for k, n in group.items()}
        cuts = unet.cutoffs({k: f(x) for k, f in runs.items()}, raw, y)
        result[title] = {split: unet.evaluate(split, runs, cuts) for split in ("val", "test")}
    result["checks"] = retraining_checks.retrained(nets, result["ensembles"])
    return result


def load():
    d = json.loads(JSON.read_bytes())
    source.require(tuple(d["protocol"]["arms"]) == unet.ARMS and len(d["runs"]) == 9, "Incomplete runs")
    for split, n in (("test", 2691), ("val", 4160)):
        for m in (*d["ensembles"][split].values(), *d["single"][split].values()):
            source.require(m["matched"]["positives"] == n, "Different matched pixels")
        for arm, m in d["ensembles"][split].items():
            source.require(abs(d["checks"][split][arm]["scores"]["ap"]-m["ap"]) < 1e-3, "Checks used other scores")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="A few steps per arm from random weights")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"),
                        help="Train every N-th network from I, so that N processes can share the GPU")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        began = time.time()
        train(1, 100, pretrained=False, save=False)
        print("seconds", time.time()-began)
    if args.train:
        train(part=args.part)
    if args.evaluate:
        JSON.write_text(json.dumps(evaluate(), indent=1) + "\n", encoding="utf8", newline="\n")
    if JSON.exists():
        record = load()
        for split in ("val", "test"):
            for name, m in {**record["ensembles"][split], **record["single"][split]}.items():
                v, q, n = m["matched"], m["equal_alerts"], m["matched"]["positives"]
                print(split, name, f"AP {m['ap']:.4f} new {m['new_ap']:.4f} | own {v['center_tp']/n:.2%} {v['outer_tp']/n:.2%}"
                      f" | equal {q['center_tp']/n:.2%} {q['outer_tp']/n:.2%} {np.round(100*np.array(q['gap_ci']), 2)}"
                      f" | AP by view {v['center_ap']:.4f} {v['outer_ap']:.4f}",
                      [round(100*q["tp"]/m["placement"]["positives"], 1) for q in m["placement"]["offsets"]])
