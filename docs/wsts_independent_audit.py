"""Verify holdout identity independently of model predictions."""
from collections import defaultdict
import hashlib
import json
import time
import sys
import numpy as np
from .wsts_independent_fetch import DATA, PLAN, OUT


def main():
    plan = json.loads(PLAN.read_text())
    selected = set(plan["tasks"])
    prior = {}
    for path in DATA.parent.rglob("????_fire_*.npz"):
        if DATA not in path.parents:
            prior.setdefault(path.stem,path)
    assert not selected.intersection(prior)
    assert not {k[5:] for k in selected}.intersection(k[5:] for k in prior)
    old = {k:p for k,p in prior.items() if k.startswith("2020_")}
    assert {k[5:] for k in old}==set(plan["excluded"])
    end = time.monotonic()+5400
    while "--wait" in sys.argv and not all((DATA/f"{k}.npz").exists() for k in selected):
        if time.monotonic()>end:
            raise TimeoutError
        time.sleep(10)
    fingerprints = defaultdict(list)
    hashes = {}
    for k,p in {**old,**{k:DATA/(k+".npz") for k in selected}}.items():
        with np.load(p) as data:
            fire = data["fire"]
            dates = data["dates"].astype("datetime64[D]")
            h = hashlib.sha256(str(fire.shape).encode()+dates.tobytes()+np.packbits(fire).tobytes()).hexdigest()
            fingerprints[h].append(k)
            hashes[k] = h
    matches = [v for v in fingerprints.values() if len(v)>1 and selected.intersection(v)]
    report = dict(prior=len(prior),prior_2020=len(old),selected=len(selected),id_overlap=0,
                  identical_dated_sequences=matches,hashes=hashes)
    (OUT/"identity.json").write_text(json.dumps(report,indent=2))
    print(len(prior),len(old),len(selected),matches)


if __name__=="__main__":
    main()
