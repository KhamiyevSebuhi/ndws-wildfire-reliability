"""Count target pixels whose bottleneck cell has multiple source bands."""
import json
import torch
from src.models.fire_graph import source_edges
from .wsts_v1_augmentation_eval import load, prepare, DATA, WIND, NEW_2023, DEVICE
from .wsts_v1_bands import OUT


def coverage(data):
    loader,y,mask = prepare(data)
    groups = []
    for x,_ in loader:
        _,_,valid = source_edges(x.to(DEVICE),4,distance_bands=True)
        present = valid.unflatten(2,(3,-1)).any(-1)
        groups.append(present.sum(-1).reshape(len(x),x.size(-2)//8,x.size(-1)//8).cpu())
    count = torch.cat(groups).repeat_interleave(8,1).repeat_interleave(8,2).numpy()
    assert count.shape == mask.shape
    return {k:dict(pixels=int((mask&(count==k)).sum()),
                   positives=int((mask&(count==k)&(y==1)).sum())) for k in range(4)}


if __name__=="__main__":
    n = len(list(NEW_2023.glob("2023_fire_*.npz")))
    result = dict(validation=coverage(load(DATA,(2018,),12,WIND)),
                  additional=coverage(load(NEW_2023,(2023,),n,NEW_2023)))
    print(result)
    (OUT/"coverage.json").write_text(json.dumps(result,indent=2))
