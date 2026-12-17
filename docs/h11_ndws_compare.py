"""H1.1: mean of paired AP differences, with shared tile bootstrap draws."""
import json
import numpy as np
from .h11_ndws import ROOT, SEEDS, verify, path
from .ndws_32952_compare import read, measure, load_split, fire_distances, PREV_FIRE_IDX
from .ndws_32952_bootstrap import bootstrap

def main():
    x,y=load_split("val","data/processed")
    assert len(y)==1877
    h=np.sort(np.random.default_rng(2026).permutation(len(y))[:625])
    prev=x[h,PREV_FIRE_IDX]
    dist=fire_distances(prev)
    labels=y[h]
    new=(prev==0)&(labels!=-1)
    far=new & (dist>5) & np.isfinite(dist)
    n=len(h)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    data={}
    estimates={}
    lines=["# H1.1 · NDWS","",
           "Əsas müqayisə 43, 44 və 45 seed-ləridir. 42 ilkin sınaqdır. FireComp və test istifadə edilməyib. Hər cütdə eyni nümunələr və eyni təlim sırası var. Baza üçün 43 və 44 əvvəlki uyğun təlimlərdəndir. Əvvəlki 30 epoch-luq təlimlərdə seçilmiş çəkilərin ilk 10 epoch üzrə də ən yaxşı olduğu yoxlanıb.",
           "", "1 252 NDWS validation nümunəsində ilk 10 epoch üzrə ən yüksək AP-new verən çəkilər seçilib. Qalan 625 nümunədə uzaq sahə bugünkü yanğından 5 pikseldən çox məsafədə olan, bu gün yanmayan və sabahın etiketi məlum olan piksellərdir. Dörd günlük tarixçə yoxdur.",
           "", f"Uzaq sahədə {far.sum()} pikselin {int((far&(labels==1)).sum())} ədədi sabah yanır. Son sütun bütün yeni sahədə ən yüksək skorlu 1% xəbərdarlıq içində uzaqda düzgün tapılanların sayıdır.",
           "", "| Seed | Model | Epoch | AP | AP-new | Uzaq AP-new | Uzaq düzgün |","|---|---|---:|---:|---:|---:|---:|"]
    curves=["","## Overfitting yoxlaması","","Oxlar seçilmiş epoch-dan 10-cu epoch-a dəyişimi göstərir. Train loss əlavə say itkisini də ehtiva edir. Validation loss yalnız seqmentasiyaya aiddir. İki itkinin səviyyəsi birbaşa müqayisə edilmir.","","| Seed | Model | Train loss | Val loss | Seçim AP-new |","|---|---|---|---|---|"]
    for seed in (42,*SEEDS):
        data[seed]={}
        estimates[seed]={}
        for flag,name in [(False,"Base"),(True,"H1")]:
            verify(seed,flag)
            folder=path(seed,flag)
            meta=read(folder/"metrics.json")
            assert np.array_equal(h,meta["holdout_tiles"])
            best=meta["best_new_epoch"]
            s=np.load(folder/"selected_by_ap_new/val_pred.npy",mmap_mode="r")[h]
            assert s.shape==labels.shape and np.isfinite(s).all()
            m=measure(s,labels,prev,dist)
            np.testing.assert_allclose(m["new"]["ap"],meta["holdout_ap_new"]["selected_by_ap_new"],atol=1e-7)
            history=meta["history"][:10]
            data[seed][name]=dict(epoch=best,metrics=m,history=history,source=folder.as_posix())
            lines.append(f"| {seed} | {name} | {best} | {m['all']['ap']:.5f} | {m['new']['ap']:.5f} | {m['far']['ap']:.5f} | {m['new']['far_hits']} |")
            print(lines[-1],flush=True)
            a,b=history[best-1],history[-1]
            curves.append(f"| {seed} | {name} | {a['train_loss']:.5f} → {b['train_loss']:.5f} | {a['val']['loss']:.5f} → {b['val']['loss']:.5f} | {a['val']['selection_ap_new']:.5f} → {b['val']['selection_ap_new']:.5f} |")
            estimates[seed][name]={}
            for key,mask in (("far",far),("new",new)):
                vals=bootstrap(s,mask,labels==1,draws)
                np.testing.assert_allclose(vals[0],m[key]["ap"],atol=1e-7)
                estimates[seed][name][key]=vals
    lines+=["","## Cüt fərqlər","","2 000 bootstrap təkrarında eyni 625 nümunədən bütün modellər üçün eyni indekslər çəkilib. Cədvəl seed-lər üzrə AP ortalamasını göstərir. İntervallar seed dəyişkənliyini və eyni hadisəyə aid nümunələr arasındakı asılılığı nəzərə almır. Validation əvvəl də istifadə edilib.","","| Seed | Metrik | Baza | H1 | H1 − baza | 95% interval |","|---|---|---:|---:|---:|---|"]
    stats=[]
    for group in [(42,),*((s,) for s in SEEDS),SEEDS,(42,*SEEDS)]:
        for key in ("far","new"):
            base,h1=[np.mean([estimates[s][name][key] for s in group],axis=0) for name in ("Base","H1")]
            diff=h1-base
            lo,hi=np.percentile(diff[1:],[2.5,97.5])
            lines.append(f"| {','.join(map(str,group))} | {key} | {base[0]:.5f} | {h1[0]:.5f} | {diff[0]:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
            stats.append(dict(seeds=group,metric=key,base=base[0],h1=h1[0],delta=diff[0],interval=[lo,hi]))
    (ROOT/"comparison.md").write_text("\n".join(lines+curves)+"\n",encoding="utf8")
    (ROOT/"comparison.json").write_text(json.dumps(dict(runs=data,stats=stats),indent=2,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    main()
