"""Frozen-model sensitivity checks. No training or test-based tuning."""
import json
import numpy as np
import torch
from .wsts_ssl_replicate_eval import (BandGraph,DEVICE,load,prepare,predict,metrics,folder,
    DATA,WIND,NEW_2023,DATA_2023,DATA_2022,DATA_2016,SEEDS,NEW)
from .wsts_ssl_replicate import OUT as REPL, CACHE

class Probe(BandGraph):
    probe = "full"

    def edges(self,inputs):
        idx,edge,valid = super().edges(inputs)
        if self.probe=="no_long":
            valid = valid.clone()
            valid[...,8:] = False
        return idx,edge,valid

    def messages(self,features,inputs):
        if self.probe=="no_graph":
            return torch.zeros_like(features)
        return super().messages(features,inputs)


def main():
    model = Probe().to(DEVICE)
    out = CACHE/"probe.json"
    refs = [json.loads((d/"evaluation.json").read_text()) for d in (CACHE,REPL)]
    results = {}
    for name,(path,wind,year) in {"2023_remaining":(NEW_2023,NEW_2023,2023),
            "validation":(DATA,WIND,2018),"2023_original":(DATA_2023,DATA_2023,2023),
            "2022":(DATA_2022,WIND,2022),"2016":(DATA_2016,DATA_2016,2016)}.items():
        n = 12 if name=="validation" else len(list(path.glob(f"{year}_fire_*.npz")))
        data = load(path,(year,),n,wind)
        loader,y,mask = prepare(data)
        truth = y[mask]==1
        p = data[0][:,1][mask]
        order = np.random.default_rng(42).permutation(len(p))
        results[name] = []
        for i,seeds in enumerate((SEEDS,NEW)):
            row = {}
            for probe in ("full","no_long","no_graph"):
                model.probe = probe
                z = np.zeros(len(p),float)
                for seed in seeds:
                    model.load_state_dict(torch.load(folder("bands",seed)/"best.pt",map_location="cpu",weights_only=True))
                    z += predict(model,loader,DEVICE,torch.cuda.is_bf16_supported())[mask]
                row[probe] = metrics(z/len(seeds),p,truth,order)
            ref = refs[i][name]["bands" if i else "566"]
            np.testing.assert_allclose(row["full"]["ap"],ref["ap"],atol=1e-8)
            assert row["full"]["far_hits"]==ref["far_hits"]
            print(name,i,[(k,round(v["ap"],6),v["far_hits"]) for k,v in row.items()],flush=True)
            results[name].append(row)
        out.write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
