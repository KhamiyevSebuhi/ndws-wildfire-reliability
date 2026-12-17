"""Combine paired event draws across matched seed groups, not across years."""
import json
from pathlib import Path
import numpy as np

root=Path("runs/wsts_mtl_repeat/m2_results")
arms=["archive","14.1","shared","m1_025","m2_1","m2_2","m2_3","m2_4"]
labels=dict(zip(arms,["Baza","H14.1","Shared 0.05","Shared 0.025","M2.1","M2.2","M2.3","M2.4"]))
def read(name):
    return json.loads((root/(name+".json")).read_text())

lines=["# M2 · Dropout və uzaq yanğın aşkarlamaları","",
"Shared modelində bottleneck çıxışındakı Dropout2d ehtimalını dəyişdik. Shared variantlarında əvvəlki dropout 0.15 idi. M2.1, M2.2 və M2.3 üçün köməkçi BCE çəkisi 0.05, dropout müvafiq olaraq 0.20, 0.25 və 0.30 oldu. M2.4 üçün köməkçi BCE çəkisi 0.025, dropout 0.25 oldu. Dropout yalnız təlimdə tətbiq edilir. H14.1 həmin əlavə itkisiz nəzarətdir. Arxiv bazasının arxitekturası və əsas itki funksiyası da fərqlidir. Təlimdə 95 hadisə və 566 pəncərə var. Tam təlim 680 addım, batch 8, dropout 0.15 və əvvəlki kosinus cədvəli ilə aparıldı. Əsas etiket və qiymətləndirmə maskası dəyişməyib.",
"",
"Əsas AP-new bugünkü ocaqlardan 5 pikseldən uzaqda yerləşən və əvvəlki dörd gündə eyni nöqtədə aşkarlama olmayan piksellərdə hesablanıb. Uzaq AP üçün məsafə 15 pikseldən çoxdur. A qrupunda 42–44, B qrupunda 45–47 seed-lərinin proqnozları ortalanır. İllik göstərici iki qrupun metriklərinin ortasıdır. Hər iki il daha əvvəl təhlil edilib. Bu sınaq yeni hadisələrdə müstəqil təsdiq vermir.",""]
def table(headers,rows):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    for row in rows:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")
def avg(ds,k,m):
    return np.mean([d["pooled"][k][m] for d in ds])
def delta(boots,metric,arm,ref):
    diff=np.mean([b[metric+arm]-b[metric+ref] for b in boots],axis=0)
    lo,hi=np.nanpercentile(diff[1:],[2.5,97.5])
    return [f"{v:+.7f}" for v in [diff[0],lo,hi]]
for year in ("cv","2020","2023_remaining"):
    cv=year=="cv"
    groups=[0] if cv else [0,1]
    ds=[read(f"{year}_{g}") for g in groups]
    boots=[dict(np.load(root/f"{year}_{g}.npz")) for g in groups]
    assert np.array_equal(boots[0]["events"],boots[-1]["events"])
    lines.extend(["## "+{"cv":"Hadisə üzrə üç bölgü","2020":"2020 · 626 pəncərə","2023_remaining":"2023 · 191 əlavə pəncərə"}[year],""])
    if cv:
        lines.extend(["Bölgülər seed 48 ilə öyrədilib. Hər bölgüyə bərabər çəki verən orta nəticə ilə bütün proqnozları birləşdirən nəticə ayrı göstərilir.",""])
        table(["Model","Orta AP-new","Orta uzaq AP"],[[labels[k],*[f"{ds[0]['mean'][k][m]:.7f}" for m in ("ap","far_ap")]] for k in arms])
    lines.extend(["Düzgün aşkarlamalar ən yüksək skorlu 1% piksel üzrə sayılıb. Son sütunda yalnız uzaq piksellər sıralanır və hər model üçün bazanın uzaq xəbərdarlıq sayı saxlanılır.",""])
    table(["Model","AP-new","Uzaq AP","Düzgün","Uzaq düzgün","Bərabər sayda uzaq xəbərdarlıqda düzgün"],
          [[labels[k],*[f"{avg(ds,k,m):.7f}" for m in ("ap","far_ap")],
            *[f"{avg(ds,k,m):.1f}" for m in ("hits","far_hits","fixed_far_hits")]] for k in arms])
    for m in ("far_ap","ap"):
        rows=[]
        for i,d in enumerate(ds):
            for j,r in d.items():
                if j.startswith(("fold_","seed_")):
                    rows.append([j,*[f"{r[k][m]:.7f}" for k in arms]])
            if not cv:
                rows.append(["AB"[i],*[f"{d['pooled'][k][m]:.7f}" for k in arms]])
        table(["Uzaq AP" if m=="far_ap" else "AP-new",*labels.values()],rows)
    if not cv:
        singles=[r for d in ds for key,r in d.items() if key.startswith("seed_")]
        table(["Model","Eyni çəkili nəzarət","Uzaq AP üstün /6","AP-new üstün /6","Uzaq AP fərqi, %","AP-new fərqi, %"],
            [[labels[k],labels[ref],*[sum(r[k][m]>r[ref][m] for r in singles) for m in ("far_ap","ap")],
              *[f"{100*(avg(ds,k,m)/avg(ds,ref,m)-1):+.2f}" for m in ("far_ap","ap")]]
             for k in arms[4:] for ref in ["m1_025" if k=="m2_4" else "shared"]])
    lines.extend(["Cüt fərqlər və 95% intervallar. Hər təkrarda eyni hadisələr bütün modellər və hər iki seed qrupu üçün birlikdə seçilib. 2 000 təkrar, seed 42. CV üçün fərqlər birləşdirilmiş proqnozlardandır. İntervallar sabit modellərə aiddir, çoxsaylı müqayisələrə düzəliş edilməyib.",""])
    table(["Fərq","Δ uzaq AP","Aşağı","Yuxarı","Δ AP-new","Aşağı","Yuxarı"],
        [[labels[k]+" − "+labels[ref],*delta(boots,"far_ap",k,ref),*delta(boots,"ap",k,ref)]
         for k in arms[4:] for ref in arms[:4]])
lines.extend(["## Overfitting","",
"2018 validasiyasında ən aşağı əsas BCE-dən 5% daxilində ən yüksək AP verən checkpoint seçilib. Son iki ölçmədə təlim AP-si artıb validasiya AP-si düşürsə və ya təlim BCE-si düşüb validasiya BCE-si artırsa xəbərdarlıq verilir. Yalnız dörd ölçmə var. Hər iki AP-nin enməsi ayrıca göstərilir. Bu göstəricilər ümumiləşdirməyə zəmanət vermir.",""])
cv=read("cv_curves")
full={**read("curves_0"),**read("curves_1")}
def summary(k):
    r=[a[k] for a in full.values()]
    return [labels[k],sum(a[k]["warning"] for a in cv.values()),sum(a["warning"] for a in r),
        sum(a["delta"]["train_ap"]<0 and a["delta"]["val_ap"]<0 for a in r),
        sum(a["selected"]<680 for a in r),
        *[f"{np.mean([a['delta'][s] for a in r]):+.6f}" for s in ("train_ap","val_ap")]]
table(["Model","CV /3","Seed /6","Hər iki AP düşüb /6","Erkən seçim /6","Orta Δtrain AP","Orta Δval AP"],[summary(k) for k in arms])
table(["Model","Seed","Seçim","Δtrain AP","Δval AP","Δtrain BCE","Δval BCE","Siqnal"],
      [[labels[k],j,r[k]["selected"],*[f"{r[k]['delta'][s]:+.6f}" for s in ("train_ap","val_ap","train_loss","val_loss")],
        "Bəli" if r[k]["warning"] else "Xeyr"] for k in arms for j,r in full.items()])
lines.extend(["## Təkrar hesablama","","Əvvəlki WSTS keşləri, hazır nəzarət modelləri və CUDA tələb olunur.","","~~~text",
"python -m docs.wsts_m2","python -m docs.wsts_m2_eval cv","python -m docs.wsts_m2_eval 0",
"python -m docs.wsts_m2_eval 1","python -m docs.wsts_m2_report","~~~",""])
Path("docs/wsts_m2_results.md").write_text("\n".join(lines),encoding="utf8")
