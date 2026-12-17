"""V1 masked-day reconstruction, followed by unchanged supervised training."""
from dataclasses import asdict
from pathlib import Path
import json

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .wsts_v1_regularization import (OUT as CONTROL, GraphUNet, DEVICE, SEEDS,
    RECIPES, datasets, fit, combine)
from .wsts_v1_augmentation_eval import evaluate_all

OUT = Path("runs/wsts_v1_ssl")
STEPS = 340


def hide_yesterday(x):
    # 0,1,6:10 are derived from today only. 2:6 run oldest to newest.
    masked = x.clone()
    masked[:,5] = 0
    return masked, x[:,5]


def reconstruction(model,x,weight):
    masked,target = hide_yesterday(x)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        logits = model(masked)[:,0]
    return F.binary_cross_entropy_with_logits(logits.float(),target,pos_weight=weight)


@torch.inference_mode()
def diagnostic(model,inputs,weight):
    model.eval()
    total = sum(len(x)*reconstruction(model,x.to(DEVICE),weight).item()
                for x in inputs.split(8))
    return total/len(inputs)


def pretrain(x,validation,seed,dest,factory=GraphUNet):
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    model = factory().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    batches = DataLoader(x,batch_size=8,shuffle=True,drop_last=True,
                         generator=torch.Generator().manual_seed(seed+1000))
    weight = torch.tensor(20.,device=DEVICE)
    step,curve = 0,[]
    while step<STEPS:
        for batch in batches:
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = reconstruction(model,batch.to(DEVICE),weight)
            loss.backward()
            opt.step()
            schedule.step()
            step += 1
            if step%170==0:
                entry = dict(step=step,train=diagnostic(model,x,weight),
                             val=diagnostic(model,validation,weight))
                curve.append(entry)
                print("pretrain",seed,entry,flush=True)
            if step==STEPS:
                break
    state = {k:v.cpu() for k,v in model.state_dict().items() if not k.startswith("final_conv.")}
    torch.save(state,dest/"backbone.pt")
    (dest/"reconstruction.json").write_text(json.dumps(curve,indent=2,allow_nan=False))
    return curve


def transfer(path,factory=GraphUNet):
    model = factory()
    missing,extra = model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=False)
    assert set(missing)=={"final_conv.weight","final_conv.bias"} and not extra
    return model


def main():
    train,val = datasets()
    x = train[0].dataset.tensors[0]
    vx = val[0].dataset.tensors[0]
    assert x.shape[:2]==(566,10)
    control = json.loads((CONTROL/"recipes.json").read_text())["dropout"]
    recipe = RECIPES["dropout"]
    assert control["settings"]==asdict(recipe)
    folder = OUT/"masked_day"
    rows = {}
    for seed in SEEDS:
        dest = folder/f"seed_{seed}"
        history = pretrain(x,vx,seed,dest)
        rows[seed] = fit(train,val,seed,recipe,dest,factory=lambda:transfer(dest/"backbone.pt"))
        rows[seed]["pretraining"] = history
    result = combine(rows,folder,val)
    variant = dict(settings=asdict(recipe),seeds=rows,validation=result)
    report = dict(control=control,variants={"masked_day":variant},
                  winner="masked_day" if result["ap"]>control["validation"]["ap"] else "control")
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    evaluate_all(OUT)


if __name__=="__main__":
    main()
