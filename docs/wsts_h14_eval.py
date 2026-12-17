"""Use H8 translations and validate both controls against archived results."""
import json
import sys
import time
import numpy as np
from . import wsts_h8_eval as h8
from .wsts_h14 import OUT, PARENTS, checkpoint, h13


def fixed_far(maps,y,mask,far,r):
    order = np.random.default_rng(42).permutation(mask.sum())
    distant = order[far[mask][order]]
    budget = r["archive"]["far_alerts"]
    truth = y[mask]==1
    for k,v in maps.items():
        chosen = distant[np.argsort(-v[mask][distant],kind="stable")[:budget]]
        r[k]["fixed_far_hits"] = int(truth[chosen].sum())
    assert r["archive"]["fixed_far_hits"]==r["archive"]["far_hits"]


def evaluate(mode,group):
    parent = PARENTS[mode]
    for name in (["cv"] if group=="cv" else h8.CASES):
        h8.evaluate(group,name,output=OUT/mode,trial=mode,parent=parent,
                    checkpoint=checkpoint,diagnostic=fixed_far)
        path = f"results/{group}/{name}.json"
        result = json.loads((OUT/mode/path).read_text())
        prior = json.loads((h8.OUT/path).read_text())
        for v in ("full",*h8.VIEWS,"shifted"):
            for metric in ("ap","hits","far_hits"):
                np.testing.assert_allclose(result[v]["archive"][metric],prior[v]["archive"][metric],atol=1e-8)
        if parent in h13.PARENTS:
            previous = h13.OUT/parent/"results"/group/f"{name}_clean_0.json"
        else:
            previous = h13.sweep.base.OUT/path
        ref = json.loads(previous.read_text())["pooled"][parent]
        for metric in ("ap","hits","far_hits"):
            np.testing.assert_allclose(result["full"][parent][metric],ref[metric],atol=1e-8)


if __name__=="__main__":
    for mode in PARENTS:
        for group,key in (("cv","fold_2"),("0","seed_44"),("1","seed_47")):
            deadline = time.monotonic()+2400
            while "--wait" in sys.argv and not (checkpoint(key,mode)/"complete.json").exists():
                if time.monotonic()>deadline:
                    raise TimeoutError((mode,key))
                time.sleep(5)
            print(mode,group,flush=True)
            evaluate(mode,group)
