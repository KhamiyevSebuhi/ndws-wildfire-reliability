"""Distance-band attention with the original V1 regularization controls."""
from dataclasses import asdict
from pathlib import Path
import json
import torch
from src.models.band_graph import BandGraph
from .wsts_v1_regularization import (OUT as CONTROL, DEVICE, SEEDS, RECIPES,
    datasets, fit, combine)
from .wsts_v1_augmentation_eval import evaluate_all

OUT = Path("runs/wsts_v1_bands")


@torch.inference_mode()
def audit(path,val):
    model = BandGraph().to(DEVICE).eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.audit = []
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        for x,_ in val[0]:
            model(x.to(DEVICE))
    present,weights = (torch.cat(items) for items in zip(*model.audit))
    assert not weights[~present].any()
    torch.testing.assert_close(weights.sum(-1),present.any(-1).float())
    multi = present.sum(-1)>1
    patterns = (present.long()*torch.tensor([1,2,4])).sum(-1)
    return dict(multiple=multi.float().mean().item(),
                patterns={i:dict(count=int((patterns==i).sum()),
                                 weights=weights[patterns==i].mean(0).tolist())
                          for i in patterns.unique().tolist()})


def main():
    train,val = datasets()
    recipe = RECIPES["dropout"]
    control = json.loads((CONTROL/"recipes.json").read_text())["dropout"]
    assert control["settings"]==asdict(recipe)
    folder = OUT/"bands"
    rows = {}
    for seed in SEEDS:
        dest = folder/f"seed_{seed}"
        rows[seed] = fit(train,val,seed,recipe,dest,factory=BandGraph)
        rows[seed]["routing"] = audit(dest/"best.pt",val)
        print(rows[seed]["routing"],flush=True)
    result = combine(rows,folder,val)
    variant = dict(settings=asdict(recipe),seeds=rows,validation=result)
    report = dict(control=control,variants={"bands":variant},
                  winner="bands" if result["ap"]>control["validation"]["ap"] else "control")
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    evaluate_all(OUT,factory=BandGraph)


if __name__=="__main__":
    main()
