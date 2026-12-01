# Səbuhinin hissəsi: bələdçi

Bu fayl sənin hissəni addım-addım izah edir: nə hazırdır, nə etməlisən, müdafiədə nə soruşula bilər.

## 1. Nə hazırdır

| Fayl | Nə edir | Plandakı gün |
|---|---|---|
| `src/constants.py` | 12 kanalın adı və **sırası**, ablation qrupları. Hamı buradan istifadə edir. | 1 |
| `src/tfrecord_io.py` | TFRecord fayllarını TensorFlow olmadan oxuyur | 1 |
| `src/prepare_data.py` | TFRecord → `.npy`, train statistikası, split kəsişmə yoxlaması, `docs/data_notes.md` | 1–2 |
| `src/data.py` | `get_dataloaders()`: komanda interfeysi `(x, y, valid)` | 2 |
| `src/metrics.py` | `compute_metrics()`: precision, recall, F1, IoU, AUC-PR, bootstrap CI | 2 |
| `tests/test_metrics.py` | Metriklər əllə hesablanmış nümunələrlə yoxlanılır | 2 |
| `src/baselines.py` | Persistence + logistic regression (2 variant) | 3 |
| `src/eda.py` | 5 qrafik + cədvəllər + reportdakı rəqəmlər (avtomatik) | 3–4 |
| `README.md`, `requirements.txt`, `.gitignore` | Repo sənədləri | 4–6 |
| `src/reproduce.py` | Bir əmrlə bütün pipeline | 10 |
| `report/sections/*.tex` | Introduction, Dataset, Experimental Setup | 4–6 |
| `presentation/outline.md` | 15 dəqiqəlik slayd planı | 8–9 |
| `src/fake_data.py` | Saxta data. Real data yüklənməmişdən əvvəl komanda kodu yoxlaya bilsin deyə. | — |

Testlər: `python -m pytest -q tests` əmri 18 testi işlədir və hamısı keçir. Yükləmə `python -m src.download_data` ilə edilir (`src/download_data.py`).

## 2. Sən nə etməlisən (sıra ilə)

### Gün 1 (30 noyabr)
1. Datanı yüklə (~2.2 GB; login lazım deyil, 2 dekabrda yoxlanılıb; diskdə ~8 GB yer saxla):
   ```powershell
   python -m src.download_data
   ```
2. Kaggle nə vaxtsa "HTTP 401/403" versə: Kaggle → Settings → *Create New Token*, `kaggle.json` faylını `C:\Users\<sən>\.kaggle\` qovluğuna qoy və yenidən işlət. **Bu faylı heç vaxt git-ə əlavə etmə.**
3. Datanı çevir (təxminən 2 dəqiqə, diskdə ~3.5 GB tutacaq):
   ```powershell
   python -m src.prepare_data
   ```
4. `docs/data_notes.md` faylını aç və bunları yoxla:
   - split ölçüləri (təxminən 15k / 1.9k / 1.7k olmalıdır),
   - −1 pikselləri var,
   - overlap = 0.

   Sonra faylı komandaya göndər. Bu, planın tələb etdiyi "təsdiqlənmiş data qeydi"dir.
5. GitHub repo yarat, bu qovluğu push et, `main` branch-ını qoru.

### Gün 2 (1 dekabr)
- Sənana de: `get_dataloaders()` və `compute_metrics()` hazırdır. İnterfeys README-dədir.
- Data hələ hazır deyilsə, komanda `src/fake_data.py` ilə işləyə bilər.

### Gün 3 (2 dekabr)
```powershell
python -m src.baselines
```
Nəticə `results/baselines_val.md` faylında olacaq. Real nəticə (2 dekabr): persistence F1 ≈ 0.22, `logreg_nbr` F1 ≈ 0.25.

### Gün 4 (3 dekabr)
```powershell
python -m src.eda
```
Qrafiklər `report/figures/`, rəqəmlər `report/generated/dataset_stats.tex` faylına yazılır. Hesabat bu rəqəmləri avtomatik götürür, əllə yazma.

### Gün 7 (6 dekabr), kod donduqdan sonra, BİR DƏFƏ
```powershell
python -m src.baselines --final-test
```

### Gün 8–9
`presentation/outline.md` əsasında slaydları hazırla və `contribution_report.pdf` yaz.

### Gün 10
Təmiz qovluğa repo-nu klonla və bunları işlət:
```powershell
pip install -r requirements.txt
python -m src.reproduce --final-test
```
Hər şey işləsə, tag qoy: `git tag v1.0-final` və `git push --tags`.

## 3. Bilməli olduğun detallar

- **GPU serverdə** CUDA versiyalı torch qur: `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu128`. Bu sətir `requirements.txt`-də də yazılıb.
- **Bu kompüterdə** Windows Application Control scipy DLL-lərini bəzən bloklayır. Ona görə AUC-PR numpy ilə yazılıb və tərifi sklearn-ninki ilə eynidir. Test sklearn işləyən yerdə ikisini müqayisə edir; bu kompüterdə də keçdi.
- **Logistic regression** `torch.nn.Linear` (bir xətti qat + sigmoid) ilə qurulub və BCE + L2 ilə L-BFGS-lə öyrədilir. Bu, sklearn-in `LogisticRegression`-u ilə eyni modeldir, sadəcə GPU-da da işləyir.
- **Threshold** validation-da (max F1) seçilir, test-də dəyişmədən istifadə olunur.
- **Artıq yoxlanılıb (2 dekabr):** Kaggle dataset adı düzgündür. Arxivdə 19 fayl var (train 15, eval 2, test 2) və adları kodla uyğundur. Real faylların ilk record-ları bizim parser ilə oxundu: 13 açar var, hər biri 4096 dəyər, etiketlər {−1, 0, 1}, NaN yoxdur.
- **Hələ yoxlanmalı:** dataset lisenziyası (Kaggle səhifəsində), `references.bib`-dəki cild və səhifə nömrələri.

## 4. Müdafiə: 10 sual və cavab

1. **Giriş və çıxış nədir, niyə labelləməyə ehtiyac yoxdur?**
   Giriş 12 kanallı 64×64 xəritədir (hava, relyef, bitki örtüyü, bugünkü yanğın). Çıxış sabahkı yanğın maskasıdır. Etiket peykin ertəsi gün özü müşahidə etdiyi yanğındır (MODIS), ona görə insan labelləməsi lazım deyil.
2. **Normallaşdırma niyə yalnız train statistikası ilə edilir?**
   Val/test statistikasını istifadə etsək, model qiymətləndirmə datası haqqında məlumat alar. Buna test sızması deyilir və nəticələr həddindən artıq yaxşı görünər. Kod: `prepare_data.train_stats` yalnız `train_x.npy`-ni oxuyur.
3. **−1 pikselləri ilə nə edirsən?**
   Bunlar naməlum piksellərdir (bulud, data yoxdur). `valid` maskası ilə həm loss-dan, həm metriklərdən çıxarılır. Onları "yanğın yoxdur" saymaq səhv olardı.
4. **Sinif balansı necədir, niyə accuracy yanıltıcıdır?**
   Piksellərin yalnız ~1–2%-i yanır. "Heç yerdə yanğın yoxdur" deyən model 98–99% accuracy alar, amma heç bir işə yaramaz.
5. **Precision, recall, F1, IoU nədir?**
   - Precision: "yanğın" dediklərimizin neçə faizi düzdür.
   - Recall: real yanğınların neçə faizini tapdıq. 1 − recall = qaçırılan yayılma.
   - F1: precision və recall-un harmonik ortası.
   - IoU: proqnoz və həqiqətin kəsişməsinin birləşməsinə nisbəti.
6. **AUC-PR niyə əsas metrikdir?**
   Bütün threshold-ları əhatə edir və balanssız datada həssasdır. ROC-AUC isə çoxlu "yanğın yoxdur" pikseli səbəbindən şişir.
7. **Persistence nədir, nə göstərdi?**
   "Sabah bu gün yanan yer yanacaq." Real datada sabahkı yanğın piksellərinin yalnız ~26%-i bu gün də yanır, ~22%-i bugünkü yanğının dərhal yanındadır, ~52%-i isə ondan uzaqdadır (yeni alovlanma və ya peyk müşahidəsindəki fərq). Bu gün yanan piksellərin ~65%-i isə sabah artıq görünmür. Ona görə persistence-in F1-i cəmi ~0.22-dir. Bu həm də göstərir ki, hədəfin böyük hissəsini heç bir model sadəcə bugünkü maskadan proqnozlaşdıra bilməz.
8. **Logistic regression nə edir, niyə U-Net-dən zəifdir?**
   Hər pikselə ayrıca baxan xətti modeldir. Yanğının hansı istiqamətə hərəkət etdiyini, yəni məkan quruluşunu görmür. `logreg_nbr` 3×3 qonşuluq əlavə edir, amma bu da çox kiçik bir kontekstdir. U-Net isə bütün xəritəni görür.
9. **Threshold niyə validation-da seçilir?**
   Test-də seçsək, test datasına uyğunlaşmış olarıq (sızma). Test yalnız bir dəfə, sonda işlədilir.
10. **Nəticəni necə təkrarlamaq olar?**
    `python -m src.reproduce`. Seed-lər sabitdir, versiyalar `requirements.txt`-də pinlənib, hər run öz konfiqini saxlayır.

**Real datada tapılan problem:** təxminən 0.3% pikseldə bütün hava kanalları 0-dır (temperatur 0 K, bu fiziki cəhətdən mümkün deyil). Deməli bu piksellərdə data yoxdur. Biz onları "temperatur < 200 K" qaydası ilə tapırıq, statistikadan çıxarırıq və normallaşdırmadan sonra 0-a (train ortalamasına) bərabər edirik. Əks halda bu piksellər −15 kimi ekstremal dəyərlər alıb modeli korlayardı.

**Əlavə tələ-suallar:** kanal sırası necə yoxlanılıb? Testdə ilk raw record kanal-kanal `.npy` ilə müqayisə olunur. Split kəsişməsi necə yoxlanılıb? Hər nümunənin hash-i hesablanır və split-lər arasında kəsişmə axtarılır.
