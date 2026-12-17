"""Replicate masked-day pretraining against the same fixed-band seeds."""
import json
from .wsts_band_ssl_budget import OUT as CACHE, datasets, trial, divergence, combine
from .wsts_graph_replication import NEW, folder

OUT = CACHE/"replication"


def main():
    train,val = datasets()
    assert train[0].dataset.tensors[0].shape[:2] == (566,10)
    OUT.mkdir(parents=True,exist_ok=True)
    results = {}
    for key in ("bands","ssl"):
        rows = {}
        for seed in NEW:
            if key=="ssl":
                row = trial(train,val,seed,True)
                root = CACHE/"ssl"
            else:
                root = folder(key,seed).parent
                row = json.loads((folder(key,seed)/"replication.json").read_text())
            assert row["stopped"]==680
            rows[seed] = row
        results[key] = dict(seeds=rows,validation=combine(rows,root,val),
                            warnings=[s for s,r in rows.items() if divergence(r)])
        print(key,results[key]["validation"]["ap"],results[key]["warnings"],flush=True)
    (OUT/"training.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
