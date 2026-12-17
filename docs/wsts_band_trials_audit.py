"""Check whether each routing change is exposed to actual validation inputs."""
import json
import torch
from .wsts_band_trials import OUT
from .wsts_v1_regularization_eval import DATA, WIND, load, prepare, DEVICE
from src.models.band_trials import tracks, DynamicGraph, BandGraph


@torch.inference_mode()
def audit():
    loader,_,_ = prepare(load(DATA,(2018,),12,WIND))
    dynamic,base = DynamicGraph(),BandGraph()
    changed,chains,wind = [],[],[]
    for x,_ in loader:
        x = x.to(DEVICE)
        active = torch.nn.functional.max_pool2d(x[:,0],8).flatten(1)>0
        t = tracks(x).unflatten(-1,(4,4))
        chains.append(t[...,3][active].sum(-1).cpu())
        ids,edges,valid = base.edges(x)
        other,_,mask = dynamic.edges(x)
        wind.append(edges[...,3][valid].abs().cpu())
        def canonical(i,v):
            return i.masked_fill(~v,-1).unflatten(-1,(3,4)).sort(-1).values
        changed.append((canonical(ids,valid)!=canonical(other,mask)).any(-1).any(-1).cpu())
    return dict(validation_source_chain_lengths=torch.bincount(torch.cat(chains).long(),minlength=5).tolist(),
                dynamic_changed_fraction=torch.cat(changed).float().mean().item(),
                wind_nonzero_fraction=(torch.cat(wind)>0).float().mean().item())


if __name__=="__main__":
    result = audit()
    print(result)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2))
