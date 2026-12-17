"""Build the frozen Yaqub handoff and compare three matched seeds, validation only."""
from pathlib import Path
import json,shutil,zipfile
import yaml
import numpy as np
from src.data import load_split
from src.metrics import best_f1_threshold,average_precision
from .h11_ndws import SEEDS,path,verify
from .h12_ndws import ROOT,directory,settings
from .ndws_32952_compare import read
from .ndws_32952_bootstrap import bootstrap
from .yaqub_check import digest,regions,metrics

DEST=ROOT/"NDWS_Sanan_v1"
def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")

def scores_for(s,masks,y):
    return {k:float(average_precision(s[m],y[m]==1)) for k,m in masks.items()}

def take(masks,ix):
    return {k:m[ix] for k,m in masks.items()}

def thresholds(s,y,masks):
    return {k:best_f1_threshold(s,y,valid=m)[0] for k,m in masks.items()}

def build():
    x,y=load_split("val")
    assert len(y)==1877
    h=np.sort(np.random.default_rng(2026).permutation(len(y))[:625])
    sel=np.setdiff1d(np.arange(len(y)),h)
    masks=regions(x,y)
    sm,hm=take(masks,sel),take(masks,h)
    candidates={}
    scores={}
    members={}
    for drop in (False,True):
        for dual in (False,True):
            key=("H1" if dual else "Base")+("_D15" if drop else "")
            members[key]=[]
            preds=[]
            for seed in SEEDS:
                if drop:
                    p=directory(seed,dual)
                    assert yaml.safe_load((p/"config.yaml").read_text())==settings(seed,dual)
                else:
                    verify(seed,dual)
                    p=path(seed,dual)
                meta=read(p/"metrics.json")
                assert np.array_equal(h,meta["holdout_tiles"])
                history=meta["history"][:10]
                assert len(history)==10
                best=max(history,key=lambda t:t["val"]["selection_ap_new"])
                assert best["epoch"]==meta["best_new_epoch"]
                s=np.load(p/"selected_by_ap_new/val_pred.npy")
                assert s.shape==y.shape and np.isfinite(s).all()
                preds.append(s)
                np.testing.assert_allclose(average_precision(s[sel][sm["new"]],y[sel][sm["new"]]==1),best["val"]["selection_ap_new"],atol=1e-7)
                members[key].append(dict(seed=seed,folder=p.as_posix(),epoch=best["epoch"],history=history))
            scores[key]=np.mean(preds,axis=0)
            candidates[key]=dict(dual=dual,dropout=0.15 if drop else 0.,
                                 selection=scores_for(scores[key][sel],sm,y[sel]))
            print(key,candidates[key]["selection"],flush=True)
    eligible=[k for k,v in candidates.items() if v["selection"]["new"]>=candidates["Base"]["selection"]["new"]]
    winner=max(eligible,key=lambda k:candidates[k]["selection"]["far"])
    print("Frozen",winner,flush=True)
    save(ROOT/"selection.json",dict(winner=winner,eligible=eligible,candidates=candidates))
    frozen=scores[winner]
    cut=thresholds(frozen[sel],y[sel],sm)
    hold=metrics(frozen[h],y[h],hm,cut)
    report=dict(holdout=hold,validation=metrics(frozen,y,masks,cut))
    for k,v in candidates.items():
        v["holdout"]=scores_for(scores[k][h],hm,y[h])
        for member in members[k]:
            p=Path(member["folder"])
            pred=np.load(p/"selected_by_ap_new/val_pred.npy",mmap_mode="r")[h]
            member["holdout"]=scores_for(pred,hm,y[h])
            np.testing.assert_allclose(member["holdout"]["new"],read(p/"metrics.json")["holdout_ap_new"]["selected_by_ap_new"],atol=1e-7)
    n=len(h)
    draws=np.vstack([np.ones(n),np.random.default_rng(42).multinomial(n,np.ones(n)/n,2000)])
    for area in ("far","new"):
        baseline=bootstrap(scores["Base"][h],hm[area],y[h]==1,draws)
        for k,v in candidates.items():
            delta=bootstrap(scores[k][h],hm[area],y[h]==1,draws)-baseline
            v[area+"_difference_vs_base"]=[float(delta[0]),*np.percentile(delta[1:],[2.5,97.5]).tolist()]
    DEST.mkdir(exist_ok=True)
    for sub in ("src","src/models","weights"):
        (DEST/sub).mkdir(exist_ok=True)
    for sub in ("src","src/models"):
        (DEST/sub/"__init__.py").write_text("")
    for f in ("data","constants","metrics","evaluate_spread","models/unet","train"):
        shutil.copyfile(f"src/{f}.py",DEST/f"src/{f}.py")
    shutil.copyfile("docs/yaqub_check.py",DEST/"check.py")
    shutil.copyfile("data/processed/stats.json",DEST/"stats.json")
    np.save(DEST/"val_pred.npy",frozen)
    info=candidates[winner]
    manifest=dict(model=winner,features=[32,64,128,256],dual=info["dual"],dropout=info["dropout"],
                  members=[],holdout_tiles=h.tolist(),thresholds=dict(selection=cut,benchmark=thresholds(frozen,y,masks)),
                  validation_sha256={f:digest(Path("data/processed")/f) for f in ("val_x.npy","val_y.npy")})
    for row in members[winner]:
        p=Path(row["folder"])
        name="seed_"+str(row["seed"])
        weights="weights/"+name+".pt"
        shutil.copyfile(p/"selected_by_ap_new/best.pt",DEST/weights)
        cfg=yaml.safe_load((p/"config.yaml").read_text())
        cfg.update(run_dir="retrain/"+name,epochs=10,patience=10)
        (DEST/(name+".yaml")).write_text(yaml.safe_dump(cfg,sort_keys=False))
        manifest["members"].append(dict(seed=row["seed"],epoch=row["epoch"],weights=weights))
    save(DEST/"manifest.json",manifest)
    save(DEST/"expected.json",report)
    save(DEST/"comparison.json",dict(candidates=candidates,members=members))
    lines=["# NDWS · H1.2", "",f"Seçilmiş model **{winner}**. 43, 44 və 45 seed-ləri üzrə sigmoid skorlarının bərabər çəkili ortası. D15 ən dərin skip bağlantısında və bottleneck çıxışında 15% Dropout2d deməkdir. H1 yanğın maskasını və məsafəni 11 mühit kanalından ayrı emal edir.","",
           "Hər seed üçün ilk 10 epoch ərzində seçim AP-new maksimumu götürülüb. 1 252 seçim nümunəsində AP-new baza ansamblından aşağı düşməmək şərti ilə ən böyük uzaq AP-new seçilib. 625 nümunə əvvəlki işlərdə də müqayisə üçün istifadə olunub. Nəticələr müstəqil test sayılmır.","",
           "| Model | Seçim AP-new | Seçim uzaq | 625 AP | 625 AP-new | 625 uzaq | Uzaq fərq, bazaya görə 95% interval |","|---|---:|---:|---:|---:|---:|---|"]
    for k,v in candidates.items():
        a,b=v["selection"],v["holdout"]
        diff,lo,hi=v["far_difference_vs_base"]
        lines.append(f"| {k} | {a['new']:.5f} | {a['far']:.5f} | {b['all']:.5f} | {b['new']:.5f} | {b['far']:.5f} | {diff:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
    lines+=["","2 000 cüt bootstrap təkrarı nümunə üzrə hesablanıb. Hadisədaxili asılılıq və seed dəyişkənliyi intervalda nəzərə alınmır.","","## Overfitting və seed dəyişkənliyi","","Oxlar seçilmiş epoch-dan 10-cu epoch-a dəyişikliyi göstərir. Train loss əlavə say itkisini də ehtiva edir. Validation loss bütün 1 877 nümunədə hesablanır və seçim üçün istifadə edilmir.","","| Model | Seed | Epoch | 625 uzaq | Train loss | Val loss | Seçim AP-new |","|---|---:|---:|---:|---|---|---|"]
    for k,rows in members.items():
        for r in rows:
            a,b=r["history"][r["epoch"]-1],r["history"][-1]
            lines.append(f"| {k} | {r['seed']} | {r['epoch']} | {r['holdout']['far']:.5f} | {a['train_loss']:.5f} → {b['train_loss']:.5f} | {a['val']['loss']:.5f} → {b['val']['loss']:.5f} | {a['val']['selection_ap_new']:.5f} → {b['val']['selection_ap_new']:.5f} |")
    (DEST/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    shutil.copyfile("docs/yaqub_readme.md",DEST/"README.md")
    (DEST/"requirements.txt").write_text("numpy>=1.24\ntorch>=2.2\nPyYAML>=6\n")
    files=sorted(f for f in DEST.rglob("*") if f.is_file() and "__pycache__" not in f.parts and "output" not in f.parts and f.name!="SHA256SUMS")
    checks=DEST/"SHA256SUMS"
    checks.write_text("".join(f"{digest(f)}  {f.relative_to(DEST).as_posix()}\n" for f in files))
    with zipfile.ZipFile(ROOT/"NDWS_Sanan_v1.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files+[checks]:
            z.write(f,f.relative_to(ROOT))

if __name__=="__main__":
    build()
