"""Four-way H1 comparison on the original NDWS validation partition."""
import json
import numpy as np
from .ndws_32952_compare import BASE,MIX,OUT,read,measure,load_split,PREV_FIRE_IDX,fire_distances
from .ndws_32952_bootstrap import bootstrap

def main():
    paths={"Base NDWS":BASE,"Base Mixed":MIX,"H1 NDWS":OUT/"h1_ndws","H1 Mixed":OUT/"h1_mixed"}
    x,y=load_split("val","data/processed")
    h=np.array(read(BASE/"metrics.json")["holdout_tiles"])
    n=len(h)
    assert n==625 and len(y)==1877
    p=x[:,PREV_FIRE_IDX]
    d=fire_distances(p)
    new=(p[h]==0)&(y[h]!=-1)
    far=new&(d[h]>5)&np.isfinite(d[h])
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    estimates={}
    results={}
    lines=["# H1 Dual Encoder + Gated Fusion","","Seed 42. İlk 10 epoch ərzində 1 252 NDWS validation nümunəsində ən yüksək AP-new verən çəkilər seçilib. Hər iki bazanın 30 epoch üzrə seçimi də həmin aralıqdadır. Aşağıdakı nəticələr qalan 625 nümunəyə aiddir. Test istifadə edilməyib.","","| Model | Epoch | AP | AP-new | Uzaq AP-new (>5 px) | Top 1% düzgün |","|---|---:|---:|---:|---:|---:|"]
    curves=["","## Təlim dinamikası","","| Model | Epoch | Train loss | Val loss | Seçim AP-new |","|---|---:|---:|---:|---:|"]
    for name,path in paths.items():
        meta=read(path/"metrics.json")
        assert np.array_equal(h,meta["holdout_tiles"])
        hist=meta["history"][:10]
        best=1+int(np.argmax([t["val"]["selection_ap_new"] for t in hist]))
        assert best==meta["best_new_epoch"] and len(hist)==10
        s=np.load(path/"selected_by_ap_new/val_pred.npy",mmap_mode="r")
        m=measure(s[h],y[h],p[h],d[h])
        np.testing.assert_allclose(m["new"]["ap"],meta["holdout_ap_new"]["selected_by_ap_new"],atol=1e-7)
        results[name]=dict(epoch=best,holdout=m,full=measure(s,y,p,d),history=hist)
        lines.append(f"| {name} | {best} | {m['all']['ap']:.5f} | {m['new']['ap']:.5f} | {m['far']['ap']:.5f} | {m['new']['hits']}/{m['new']['alerts']} |")
        print(lines[-1],flush=True)
        for t in hist:
            curves.append(f"| {name} | {t['epoch']} | {t['train_loss']:.6f} | {t['val']['loss']:.6f} | {t['val']['selection_ap_new']:.6f} |")
        estimates[name]={}
        for k,mask in (("new",new),("far",far)):
            a=bootstrap(s[h],mask,y[h]==1,draws)
            np.testing.assert_allclose(a[0],m[k]["ap"],atol=1e-7)
            estimates[name][k]=a
    lines+=["","## Fərqlər və 95% intervallar","","2 000 cüt bootstrap seçməsi. Eyni hadisənin müxtəlif nümunələri arasında asılılıq və seed dəyişkənliyi nəzərə alınmır. Validation əvvəllər də istifadə olunub.",""]
    for a,b in [("H1 Mixed","Base Mixed"),("H1 NDWS","Base NDWS"),("H1 Mixed","H1 NDWS"),("Base Mixed","Base NDWS")]:
        for k in ("new","far"):
            diff=estimates[a][k]-estimates[b][k]
            lo,hi=np.percentile(diff[1:],[2.5,97.5])
            lines.append(f"- {a} − {b} ({k}) {diff[0]:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    (OUT/"h1_compare.md").write_text("\n".join(lines+curves)+"\n",encoding="utf8")
    (OUT/"h1_compare.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    main()
