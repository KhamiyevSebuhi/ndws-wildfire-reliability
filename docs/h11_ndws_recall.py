"""Select thresholds on 1,252 validation tiles. Apply unchanged on 625 others."""
import json
import numpy as np
from .h11_ndws import path, ROOT, SEEDS
from .ndws_32952_compare import load_split, PREV_FIRE_IDX, fire_distances, read

def evaluate(score,y,mask,sel,hold):
    z=score[sel][mask[sel]]
    target=y[sel][mask[sel]]==1
    pos=z[target]
    k=int(np.ceil(.70*len(pos)))
    t=np.partition(pos,len(pos)-k)[len(pos)-k]
    chosen=z>=t
    s=score[hold][mask[hold]]
    truth=y[hold][mask[hold]]==1
    alert=s>=t
    tp=int((truth & alert).sum())
    fp=int(alert.sum())-tp
    fn=int(truth.sum())-tp
    return dict(threshold=float(t),selection_recall=float(chosen[target].mean()),
                selection_precision=float(target[chosen].mean()),tp=tp,fp=fp,fn=fn,
                recall=tp/(tp+fn),precision=tp/(tp+fp),f1=2*tp/(2*tp+fp+fn))

def main():
    x,y=load_split("val","data/processed")
    prev=x[:,PREV_FIRE_IDX]
    dist=fire_distances(prev)
    new=(prev==0)&(y!=-1)
    far=new&(dist>5)&np.isfinite(dist)
    hold=np.sort(np.random.default_rng(2026).permutation(len(y))[:625])
    sel=np.setdiff1d(np.arange(len(y)),hold)
    rows=[]
    for seed in (42,*SEEDS):
        for flag,name in ((False,"Base"),(True,"H1")):
            p=path(seed,flag)
            assert np.array_equal(hold,read(p/"metrics.json")["holdout_tiles"])
            score=np.load(p/"selected_by_ap_new/val_pred.npy",mmap_mode="r")
            for key,mask in (("all",y!=-1),("new",new),("far",far)):
                rows.append(dict(seed=seed,model=name,area=key,**evaluate(score,y,mask,sel,hold)))
    lines=["# 70% recall hədəfi", "", "Hər model, seed və sahə üçün ayrıca hədd 1 252 seçim nümunəsində ən azı 70% recall verən ən yüksək skordur. Hədlər digər 625 nümunədə dəyişdirilməyib. Eyni anda üç hədd tətbiq edilmir. AP-new əsasında seçilən çəkilər istifadə olunub. Bunlar müstəqil test nəticələri deyil.","","| Seed | Model | Sahə | Hədd | Seçim recall | Recall | Precision | F1 | TP | FP | FN |","|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| {seed} | {model} | {area} | {threshold:.5f} | {selection_recall:.2%} | {recall:.2%} | {precision:.2%} | {f1:.2%} | {tp} | {fp} | {fn} |".format(**r))
    lines+=["","## Seed 43–45 ortalamaları",""]
    for name in ("Base","H1"):
        for key in ("all","new","far"):
            group=[r for r in rows if r["seed"] in SEEDS and r["model"]==name and r["area"]==key]
            avg={k:np.mean([r[k] for r in group]) for k in ("recall","precision","tp","fp","fn","f1")}
            lines.append(f"- {name} ({key}) "+ "recall {recall:.2%}, precision {precision:.2%}, F1 {f1:.2%}, TP {tp:.0f}, FP {fp:.0f}, FN {fn:.0f}".format(**avg))
            print(lines[-1])
    (ROOT/"recall70.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    (ROOT/"recall70.json").write_text(json.dumps(rows,indent=2),encoding="utf8")

if __name__=="__main__":
    main()
