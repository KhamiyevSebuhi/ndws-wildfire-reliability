"""Re-evaluate all control checkpoints alongside each sequential H12 trial."""
import sys
import time
import json
import numpy as np
from .wsts_h10_eval import evaluate, CASES
from .wsts_h12_sweep import OUT, VARIANTS, checkpoint, base


def score(mode,group):
    for name in (["cv"] if group=="cv" else CASES):
        evaluate(group,name,output=OUT/mode,modes=(*base.MODES,mode),
                 checkpoint=checkpoint,reference="hybrid",extra_controls=("distance",))
        old,new = [json.loads((p/"results"/group/f"{name}.json").read_text())
                   for p in (base.OUT,OUT/mode)]
        for policy in ("pooled","ap_only"):
            for arm,row in old[policy].items():
                for metric in ("ap","hits","far_hits","fixed_far_hits","macro"):
                    if metric in row:
                        np.testing.assert_allclose(row[metric],new[policy][arm][metric],atol=1e-8)


if __name__=="__main__":
    for mode in VARIANTS:
        for group,key in (("cv","fold_2"),("0","seed_44"),("1","seed_47")):
            deadline = time.monotonic()+2400
            while "--wait" in sys.argv and not (checkpoint(key,mode)/"complete.json").exists():
                if time.monotonic()>deadline:
                    raise TimeoutError((mode,key))
                time.sleep(5)
            print(mode, group, flush=True)
            score(mode,group)
