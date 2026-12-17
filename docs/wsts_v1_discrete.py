"""Discrete hard routing with the original V1 regularization controls."""
from dataclasses import asdict
from pathlib import Path
import json
import torch
from src.models.discrete_graph import DiscreteGraph
from .wsts_v1_regularization import (OUT as CONTROL, DEVICE, SEEDS, RECIPES,
    datasets, fit, combine)
from .wsts_v1_augmentation_eval import evaluate_all

OUT = Path("runs/wsts_v1_discrete")


@torch.inference_mode()
def audit(path,val):
    model = DiscreteGraph().to(DEVICE).eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.audit = []
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        for x,_ in val[0]:
            model(x.to(DEVICE))
    available,used = torch.cat(model.audit).unbind(-1)
    assert (used<=available).all()
    return dict(histogram=torch.bincount(used.flatten(),minlength=9).tolist(),
                changed=(used!=available.clamp_max(4)).float().mean().item(),
                variable=(used.amax(1)!=used.amin(1)).float().mean().item())


def main():
    train,val = datasets()
    recipe = RECIPES["dropout"]
    control = json.loads((CONTROL/"recipes.json").read_text())["dropout"]
    assert control["settings"]==asdict(recipe)
    folder = OUT/"discrete"
    rows = {}
    for seed in SEEDS:
        dest = folder/f"seed_{seed}"
        rows[seed] = fit(train,val,seed,recipe,dest,factory=DiscreteGraph)
        rows[seed]["routing"] = audit(dest/"best.pt",val)
        print(rows[seed]["routing"],flush=True)
    result = combine(rows,folder,val)
    variant = dict(settings=asdict(recipe),seeds=rows,validation=result)
    report = dict(control=control,variants={"discrete":variant},
                  winner="discrete" if result["ap"]>control["validation"]["ap"] else "control")
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    evaluate_all(OUT,factory=DiscreteGraph)


if __name__=="__main__":
    main()
