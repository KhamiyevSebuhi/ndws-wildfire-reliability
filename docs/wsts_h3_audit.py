"""Quantify the age perturbation without using labels to choose permutations."""
import json
import torch
from .wsts_h3 import OUT, AgeGraph, training, load
from .wsts_h3_eval import NEW_2023


def audit(x):
    a,b = AgeGraph(),AgeGraph(shuffle=True)
    total = changes = windows = occupied = 0
    ages = torch.zeros(4,dtype=torch.long)
    for batch in torch.from_numpy(x).split(32):
        active = a.extra_inputs(batch,False)[:,0].bool()
        d1,d2 = a.day_masks(batch),b.day_masks(batch)
        assert torch.equal(d1.any(1),d2.any(1))
        lag = d1.long().argmax(1)
        changed = (lag!=d2.long().argmax(1)) & active
        ages += torch.bincount(lag[active],minlength=4)
        total += int(active.sum())
        changes += int(changed.sum())
        occupied += int(active.flatten(1).any(1).sum())
        windows += int(changed.flatten(1).any(1).sum())
    return dict(total=total,changed=changes,ages=ages.tolist(),occupied=occupied,windows_changed=windows)


if __name__=="__main__":
    torch.set_num_threads(2)
    result = dict(train=audit(training()[0]))
    n = len(list(NEW_2023.glob("2023_fire_*.npz")))
    result["additional"] = audit(load(NEW_2023,(2023,),n,NEW_2023)[0])
    print(result)
    (OUT/"permutation.json").write_text(json.dumps(result,indent=2))
