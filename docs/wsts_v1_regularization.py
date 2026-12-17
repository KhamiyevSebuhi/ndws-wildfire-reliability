"""Validation-only training controls for V1 and subsequent experiments."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import shutil
import numpy as np
import torch
from torch.utils.data import DataLoader

from .wsts_v1_duration import (GraphUNet, load, CONTROL, DATA, WIND, describe, DEVICE,
    SOURCE_SETS, EXPANSION_SET, prepare, measure, spread_bce, rank_metrics, average_precision)

OUT = Path("runs/wsts_v1_regularization")
SEEDS = (42,43,44)


@dataclass(frozen=True)
class Recipe:
    cosine: bool = False
    dropout: float = 0.
    decay: float = 1e-4
    steps: int = 680
    interval: int = 170
    patience: int = 2
    tolerance: float = .05


RECIPES = {
    "fixed": Recipe(),
    "cosine": Recipe(cosine=True),
    "dropout": Recipe(cosine=True,dropout=.15),
    "decay": Recipe(cosine=True,dropout=.15,decay=.01),
}


def choose(rows, tolerance):
    floor = min(r["val"]["loss"] for r in rows)
    eligible = [r for r in rows if r["val"]["loss"] <= (1+tolerance)*floor]
    return max(eligible,key=lambda r:(r["val"]["ap"],-r["step"]))


def fit(train, val, seed, recipe, dest, factory=GraphUNet, augment=None, auxiliary=None,
        training_dataset=None, after_step=None, sampler=None, objective=None, lr_start=.001):
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    dataset = train[0].dataset if training_dataset is None else training_dataset
    batches = DataLoader(dataset,batch_size=8,shuffle=sampler is None,sampler=sampler,drop_last=True,
                         generator=torch.Generator().manual_seed(seed))
    if not len(batches):
        raise ValueError("Training requires a full batch")
    model = factory().to(DEVICE)
    if recipe.dropout:
        drop = torch.nn.Dropout2d(recipe.dropout)
        model.bottleneck.register_forward_hook(
            lambda module, args, out: drop(out) if module.training else out)
    opt = torch.optim.AdamW(model.parameters(),lr=lr_start,weight_decay=recipe.decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=recipe.steps,eta_min=1e-5)
                 if recipe.cosine else None)
    weight = torch.tensor(20.,device=DEVICE)
    amp = torch.cuda.is_bf16_supported()
    rows = []
    step, stale, lowest = 0, 0, float("inf")
    while step < recipe.steps and stale < recipe.patience:
        model.train()
        for x,y,*reference in batches:
            x,y = x.to(DEVICE),y.to(DEVICE)
            if augment is not None:
                x,y = augment(x,y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
                logits = model(x)[:,0]
            # Optional clean reference is used only for ranking eligibility and distances.
            if reference and (len(reference)!=1 or augment is not None or objective is None):
                raise ValueError("Expected aligned ranking reference without extra augmentation")
            ranking_x = reference[0].to(DEVICE) if reference else x
            loss = spread_bce(logits,y,weight) if objective is None else objective(logits,y,ranking_x,weight)
            if auxiliary is not None:
                loss = loss + auxiliary(logits,y,x)
            loss.backward()
            lr = opt.param_groups[0]["lr"]
            opt.step()
            if scheduler is not None:
                scheduler.step()
            step += 1
            if after_step is not None:
                after_step(model, step)
            if step%recipe.interval and step!=recipe.steps:
                continue
            tr,_ = measure(model,train,weight,amp)
            va,s = measure(model,val,weight,amp)
            if not np.isfinite(list(tr.values())+list(va.values())).all():
                raise ValueError("Invalid metrics")
            stale = 0 if va["loss"]<lowest else stale+1
            lowest = min(lowest,va["loss"])
            rows.append(dict(step=step,lr=lr,train=tr,val=va,gap=va["loss"]-tr["loss"]))
            torch.save(model.state_dict(),dest/f"step_{step}.pt")
            np.save(dest/f"val_{step}.npy",s)
            (dest/"curve.json").write_text(json.dumps(rows,indent=2))
            if stale>=recipe.patience or step==recipe.steps:
                break
            model.train()
    best = choose(rows,recipe.tolerance)
    shutil.copyfile(dest/f"step_{best['step']}.pt",dest/"best.pt")
    print(dest,step,best["step"],round(best["val"]["ap"],6),flush=True)
    return dict(selected=best["step"],stopped=step,curve=rows)


def datasets():
    parts = [load(*spec) for spec in (*SOURCE_SETS, EXPANSION_SET)]
    training = tuple(np.concatenate(a) for a in zip(*parts))
    del parts
    validation = load(DATA,(2018,),12,WIND)
    assert describe(training)==json.loads((CONTROL/"summary.json").read_text())["train"]
    assert set(training[2]).isdisjoint(validation[2])
    return prepare(training),prepare(validation)


def combine(rows,folder,val):
    _,y,mask = val
    preds = []
    chosen = []
    for seed,r in rows.items():
        chosen.append(next(a for a in r["curve"] if a["step"]==r["selected"]))
        preds.append(np.load(folder/f"seed_{seed}"/f"val_{r['selected']}.npy"))
    s = np.mean(preds,axis=0,dtype=float)
    result = rank_metrics(s,y,mask,np.random.default_rng(42).permutation(int(mask.sum())))
    result["all_new"] = average_precision(s[y!=-1],y[y!=-1]==1)
    for split in ("train","val"):
        result[split] = {k:float(np.mean([c[split][k] for c in chosen])) for k in ("ap","loss","all_new")}
    return result


def main():
    train,val = datasets()
    report = {}
    for name,recipe in RECIPES.items():
        folder = OUT/name
        rows = {seed:fit(train,val,seed,recipe,folder/f"seed_{seed}") for seed in SEEDS}
        result = combine(rows,folder,val)
        report[name] = dict(settings=asdict(recipe),seeds=rows,validation=result)
        print(name,result,flush=True)
        (OUT/"recipes.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    winner = max(report,key=lambda name:report[name]["validation"]["ap"])
    (OUT/"selection.json").write_text(json.dumps({"winner":winner}))


if __name__=="__main__":
    main()
