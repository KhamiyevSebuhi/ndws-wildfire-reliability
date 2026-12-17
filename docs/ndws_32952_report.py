"""Write a portable summary of the NDWS run. No raw arrays are exported."""
import csv
from .ndws_32952_compare import read,OUT,BASE,MIX

results=read(OUT/"comparison.json")
intervals=read(OUT/"intervals.json")
data=read(OUT/"data.json")
rows=[]
runs={"NDWS":BASE,"Mixed":MIX,"NDWS_fine":OUT/"control_fine","Fine":OUT/"fine"}
for name,path in runs.items():
    r=results[name]
    for scope,rule in [("holdout625","AP-new"),("holdout625","AP-all"),("val1877","full")]:
        m=r[rule]
        rows.append(dict(run=name,scope=scope,selection="AP-new" if rule=="full" else rule,
                  epoch=r["all_epoch" if rule=="AP-all" else "selection_epoch"],
                  ap=m["all"]["ap"],ap_new=m["new"]["ap"],ap_new_gt5=m["far"]["ap"],
                  alerts=m["new"]["alerts"],hits=m["new"]["hits"],recall=m["new"]["recall"],
                  precision=m["new"]["precision"],far_hits_in_global=m["new"]["far_hits"],
                  far_only_alerts=m["far"]["alerts"],far_only_hits=m["far"]["hits"]))
with (OUT/"comparison.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
lines=["# NDWS və FireComp · Sənan, U-Net","",
"Seed 42 ilə eyni distance + auxiliary count U-Net və focal loss istifadə edilib. 14 979 NDWS train nümunəsinə 17 973 FireComp nümunəsi əlavə olunub. FireComp-da yalnız bugünkü yanğın maskası ölçülüb, 11 mühit kanalı neytral qiymətlər alıb. Qalan məlumat NDWS-dən gəlir. Test açılmayıb.",
"",
"Əvvəlki 1 877 validation nümunəsi dəyişməyib. 1 252 nümunə checkpoint seçiminə ayrılıb. Qalan 625 nümunə ilə seçimdən sonrakı müqayisə aparılıb. Bunlar əvvəl də istifadə edilmiş validation nümunələridir. Əsas seçim AP-new ilə aparılır. Tam validation nəticələrinə seçim nümunələri daxildir.",
"",
"AP bütün etibarlı piksellərə, AP-new bu gün yanğın görünməyən etibarlı piksellərə aiddir. Uzaq AP-new üçün bugünkü ocaqdan məsafə 5 pikseldən çoxdur. WSTS-in dörd günlük tarixçə şərti burada tətbiq edilmir. Xəbərdarlıqlar AP-new sahəsində skorların ən yüksək 1%-idir. Uzaq düzgün sütunu bu xəbərdarlıqların içində uzaq məsafədə düzgün tapılanların sayıdır.",
"",
"NDWS və Mixed sıfırdan 30 epoch öyrədilib. NDWS_fine və Fine müvafiq olaraq NDWS və Mixed modellərinin seçilmiş çəkilərindən başlayıb, yalnız NDWS train-də 3 epoch 0.0001 öyrənmə sürəti ilə bütün qatları yeniləyib. Optimizer yenidən yaradılıb.",
""]
def table(headers,values):
    lines.extend(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    for row in values:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")
for scope in ("holdout625","val1877"):
    lines.extend(["## "+scope,""])
    table(["Model","Epoch","AP","AP-new","Uzaq AP-new","Düzgün / xəbərdarlıq","Recall","Uzaq düzgün"],
          [[r["run"],r["epoch"],*[f"{r[k]:.6f}" for k in ("ap","ap_new","ap_new_gt5")],
            f"{r['hits']} / {r['alerts']}",f"{r['recall']:.2%}",r["far_hits_in_global"]]
           for r in rows if r["scope"]==scope and r["selection"]=="AP-new"])
lines.extend(["## Təlim addımları və overfitting","",
"Batch ölçüsü 16-dır. Tam olmayan son batch buraxılır. 30 epoch üçün NDWS-də 28 080, Mixed-də 61 770 batch var. 28 080 addım həddini keçməyən son tam Mixed epoch 13-dür (26 767 batch). Bu təxmini müqayisədir. Həmin həddə seçilmiş epoch %d, 625 nümunədə AP-new %.6f."%(results["budget"]["selected"],results["budget"]["holdout"]["new"]["ap"]),
"","Train loss əlavə say itkisini də ehtiva edir. Validation loss yalnız seqmentasiya itkisidir. Hər birinin zamanla dəyişməsi ayrıca şərh edilməlidir.",""])
table(["Model","Seçilmiş epoch","Son epoch","Train loss (seçilmiş → son)","Val loss (seçilmiş → son)","Seçim AP-new (seçilmiş → son)"],
      [[k,results[k]["selection_epoch"],results[k]["epochs"],
       *[f"{results[k]['chosen'][m]:.5f} → {results[k]['last'][m]:.5f}" for m in ("train","val","selection_new")]] for k in runs])
lines.extend(["## Fərqlər","",
"625 nümunədən eyni indekslərlə 2 000 cüt bootstrap təkrarı. 95% interval yalnız hazır modellər üçün nümunə dəyişkənliyini əks etdirir. Yaxın və ya əlaqəli yanğın şəkilləri müstəqil olmaya bilər. Tək seed və çoxsaylı müqayisələr nəticənin şərhini məhdudlaşdırır.",""])
table(["Metrik","Fərq","Δ","Aşağı","Yuxarı"],[[m,k,*[f"{v:+.6f}" for v in vals]] for m,items in intervals.items() for k,vals in items.items()])
lines.extend(["## Data yoxlaması","","FireComp daxilində 17 931 unikal maska cütü var. 42 əlavə təkrar sətir saxlanılıb. NDWS train ilə 4, validation ilə 0 eyni FireComp maska cütü tapılıb. İlkin NDWS train və validation arasında 10 ortaq maska cütü var. Eyni maska cütü bütün kanalların və ya hadisənin eyni olduğunu sübut etmir. Bölünmə dəyişdirilməyib.",
"","[FireComp](https://huggingface.co/datasets/justuskarlsson/FireComp) · [NDWS](https://arxiv.org/abs/2112.02447) · [CSV](comparison.csv) · [Məlumat yoxlaması](data.json)",""])
(OUT/"report.md").write_text("\n".join(lines),encoding="utf8")
