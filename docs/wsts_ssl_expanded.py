"""Change the masked-day pretraining pool with both original and expanded fine-tuning."""
import json
from dataclasses import asdict
from pathlib import Path
from .wsts_bands_798 import EXP, expanded_data, prepare, SEEDS, RECIPES, fit, combine
from .wsts_v1_ssl import OUT as OLD, pretrain, transfer

OUT = Path("runs/wsts_ssl_expanded")


def main():
    exp = json.loads((EXP/"training.json").read_text())["variants"]
    data,full,val = expanded_data(exp)
    small = prepare(tuple(a[:566] for a in data))
    assert len(set(data[2][:566]))==95 and set(data[2][:566]).isdisjoint(data[2][566:])
    old = json.loads((OLD/"training.json").read_text())
    report = dict(v1=old["control"],ssl566=old["variants"]["masked_day"],v1_798=exp["plus_40"])
    cfg = RECIPES["dropout"]
    assert all(r["settings"]==asdict(cfg) for r in report.values())
    for name,train in [("ssl798_to566",small),("ssl798",full)]:
        rows = {}
        for seed in SEEDS:
            backbone = OUT/"pretrain"/f"seed_{seed}"
            if not (backbone/"reconstruction.json").exists():
                pretrain(full[0].dataset.tensors[0],val[0].dataset.tensors[0],seed,backbone)
            dest = OUT/name/f"seed_{seed}"
            marker = dest/"complete.json"
            if not marker.exists():
                row = fit(train,val,seed,cfg,dest,factory=lambda:transfer(backbone/"backbone.pt"))
                marker.write_text(json.dumps(row,allow_nan=False))
            rows[seed] = json.loads(marker.read_text())
        result = combine(rows,OUT/name,val)
        report[name] = dict(settings=asdict(cfg),seeds=rows,validation=result)
        print(name,result,flush=True)
        (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
