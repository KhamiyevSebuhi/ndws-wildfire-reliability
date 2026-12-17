"""Frozen member predictions for WSTS ensemble comparisons."""
from pathlib import Path
import json
import numpy as np
import torch
from . import wsts_independent_eval as fixed
from .wsts_h7_eval import CASES, load, ap

ROOT = Path("runs/wsts_ensemble_dev")
MODELS = ("archive","14.1","13.3","14.4")
GROUPS = ((42,43,44),(45,46,47))


def verify_checkpoints():
    hashes = json.loads((fixed.OUT/"checkpoints.json").read_text())
    for k in MODELS:
        for seed in range(42,48):
            p = fixed.weights(k,seed)
            assert fixed.digest(p)==hashes[str(p)]


def predict_data(data,name):
    folder = ROOT/name
    folder.mkdir(exist_ok=True,parents=True)
    x,y,ids = data
    loader,_,mask = fixed.prepare(data)
    np.savez(folder/"labels.npz",y=y,ids=ids,mask=mask,far=x[:,1]<1/16)
    for i,seeds in enumerate(GROUPS):
        for k in MODELS:
            target = folder/f"{i}_{k}.npy"
            model = (fixed.BlurGraph() if k.startswith("14.") else fixed.BandGraph()).to(fixed.DEVICE)
            score = np.zeros(y.shape,dtype=np.float64)
            for seed in seeds:
                model.load_state_dict(torch.load(fixed.weights(k,seed),map_location="cpu",weights_only=True))
                score += fixed.predict(model,loader,fixed.DEVICE,torch.cuda.is_bf16_supported())
            score /= len(seeds)
            if name=="2020":
                ref = json.loads((fixed.OUT/"summary.json").read_text())["groups"]["AB"[i]][k]
            else:
                arm = {"archive":"14.1","13.3":"14.4"}.get(k,k)
                ref = json.loads((Path("runs/wsts_h14")/arm/"results"/str(i)/f"{name}.json").read_text())["full"][k]
            np.testing.assert_allclose(ap(score[mask],y[mask]==1),ref["ap"],atol=1e-8)
            np.save(target,score)
        print(name,i,"verified",flush=True)


def development():
    verify_checkpoints()
    used = set()
    for name,(path,wind,year) in CASES.items():
        assert year in (2016,2018,2022,2023)
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
        ids = set(data[2])
        assert not ids & used
        used.update(ids)
        predict_data(data,name)
        del data
    (ROOT/"development_events.json").write_text(json.dumps(sorted(used),indent=2))


if __name__=="__main__":
    development()
