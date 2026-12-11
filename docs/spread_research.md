# NDWS-də yeni yanan sahəni necə daha yaxşı proqnozlaşdıraq?

## Bizim nəticə nəyi ölçür?

Layihənin əsas sualı budur. Bu gün peykdə yanğın görünməyən, sabah üçün etiketi məlum olan piksellər arasında sabah harada yanğın görünəcək? Bu tərif əvvəldən mövcud yanğının yayılmasını, ayrıca başlayan yanğını və əvvəlki gün peykin aşkarlaya bilmədiyi yanğını eyni müsbət sinfə daxil edə bilər. Xəritənin rəngi modelin sıralama skorunu göstərir. Rəngi faiz ehtimalına çevirmək ayrıca kalibrasiya yoxlaması tələb edir. [NDWS məlumatının yaradılması](https://arxiv.org/pdf/2112.02447) · [Layihənin metrikləri](../src/metrics.py)

Team 7-nin validasiya çıxışında uyğun 7 342 003 pikselin 83 088-də sabah yanğın müşahidə olunub. Müsbət pay 1,13%-dir. Multiscale modelin AP-new göstəricisi 0,2629, Standard modelinki 0,2592-dir. Attention modelin seçilmiş həddə recall göstəricisi 0,3457, precision göstəricisi 0,2950-dir. Hədlər bütün məlum piksellərin F1 göstəricisinə görə seçilib. Bu səbəbdən həm yeni sahədə mümkün olan F1-i, həm də eyni sayda xəbərdarlıq edərkən hansı modelin daha çox düzgün piksel seçdiyini ayrıca ölçmək lazımdır. Mənbə komandanın 37–39 nömrəli Slurm işlərindən saxlanan validasiya proqnozları və paylaşdığı müqayisə cədvəlidir. [AP və həddin hesablanması](../src/metrics.py)

## Eyni problem üzrə digər qruplar nə tapıb?

- Huot və həmkarları NDWS-in ilkin testində sabahkı bütün məlum piksellər üzrə CNN üçün PR-AUC 0,284, bugünkü yanğın maskasını sabaha köçürən model üçün 0,115 alıblar. CNN-dən bugünkü yanğın maskası çıxarılanda göstərici 0,068-ə düşüb. Müəlliflər kiçik yanğınların itirilməsini və hamar, artıq geniş sərhədləri də təsvir ediblər. Bütün piksellər üzrə bu ölçü bizim AP-new göstəricimizdən fərqli sualı cavablandırır. [Huot və b., cədvəl II və IV](https://arxiv.org/pdf/2112.02447)
- Fitzgerald və həmkarları 64×64 test şəkillərində ayrıca yeni yanğın piksellərini ölçüblər. 12 giriş kanalı ilə F1-new U-Net üçün 0,271, Attention U-Net üçün 0,307, WPN üçün 0,310 olub. WPN bütün piksellərdə 0,401 alıb. Bizim Attention nəticəmiz 0,3183 ilə oxşar miqyasdadır. Validasiya və test bölgüsü, həddin seçilməsi və arxitektura fərqləri üstünlük haqqında nəticə çıxarmağa imkan vermir. [Fitzgerald və b., cədvəl 3 və 5](https://api.mountainscholar.org/server/api/core/bitstreams/270d8643-1ce6-4129-be21-2d33b93d1849/content#page=11)
- Karlsson və həmkarları MODIS və VIIRS girişləri və hədəflərini qarşılıqlı müqayisə ediblər. Öz təcrübələrində sabahkı MODIS yanğın maskasını proqnozlaşdırmaq VIIRS maskasını proqnozlaşdırmaqdan daha çətin olub. Bu müşahidə uzaqdakı buraxılmış piksellərin bir hissəsi üçün ölçmə səs-küyünü mümkün izah edir. Bizim nümunələrdə səbəbi müəyyənləşdirmək üçün müstəqil müşahidə lazımdır. [Karlsson və b.](https://arxiv.org/abs/2503.08580)

## Təklif olunan təcrübə ardıcıllığı

1. **GPU işlətmədən məsafə bazasını qurmaq.** Hər piksel üçün həmin şəkildə bu gün yanan ən yaxın pikselə Evklid məsafəsi hesablanır. Skor üçün `1/(1+d)` götürülür. Bugün heç bir yanğın görünməyən şəkillərdə skoru sıfır qoyub həmin qrupu ayrıca göstərmək lazımdır. Bu baza xəritəsinin də, üç U-Net xəritəsinin də AP-new göstəricisini eyni maskada hesablamaq kifayətdir. Model məsafə bazasını üstələyirsə, girişlərdə sadəcə yanğına yaxınlıqdan əlavə sıralama siqnalı var. Bunun hansı girişdən gəldiyini ayrıca ablyasiya göstərə bilər.
2. **Xətanın yerini ölçmək.** Məsafəni eyni Evklid qaydası ilə `0 < d ≤ √2` (səkkiz qonşu), `√2 < d ≤ 5`, `d > 5` və həmin şəkildə müşahidə olunan yanğın yoxdur qruplarına bölmək. Hər qrup üçün uyğun piksel sayını, müsbət sayı və payını, TP, FP, FN, precision və recall göstərmək. Şəklin kənarında məsafə yalnız görünən yanğına qədər ölçülür. Reponun train EDA-sında sabah yanan bütün piksellərin 51,97%-i bugünkü yanğının 3×3 qonşuluğundan kənardadır. Həmin say bugünkü etiketi naməlum olan pikselləri də əhatə edir. Validasiya üçün eyni hesabı məlum yeni sahə maskası ilə təkrar etmək lazımdır. [EDA nəticəsi](../results/eda_stats.json) · [Qonşuluğun tərifi](../src/eda.py)
3. **Həddin təsirini ayırmaq.** Hər saxlanan proqnoz üçün `best_f1_threshold(scores, y, valid=new_area)` hesablanır. Bu hədd gələcək test üçün validasiyada dondurulur. Eyni validasiyada seçilib ölçülən F1 optimist ola bilər. Əlavə olaraq eyni xəbərdarlıq büdcəsində, məsələn yeni sahənin ən yüksək skorlu 1%-ində, hər modelin tapdığı həqiqi yanğınların sayını ölçmək olar. Bərabər skorlarda bütün modellər üçün eyni seçim qaydası tətbiq edilməlidir. AP həddən asılı olmadığı üçün əsas müqayisə olaraq qalır. [Həddin hazır funksiyası](../src/metrics.py)
4. **Bir nəzarətli təlim.** Eyni Standard U-Net, eyni seed, split və epoch seçimi ilə adi Focal və spread-focused Focal müqayisə edilsin. Hazır konfiqurasiyada loss bütün məlum sahənin orta Focal itkisini yeni sahənin orta itkisi ilə bərabər çəkidə birləşdirir. Validasiya üzrə yeni sahə məlum piksellərin təxminən 97,9%-ni tutur. Buna görə əlavə termin əsasən qalan piksellərin nisbi çəkisini azaldır. Çətin yeni pozitivlərə ayrıca böyük çəki vermir. Bu nisbət piksel sayına aiddir, qrupların real gradient payını ölçmür. Əgər model yaxın və uzaq hissədə fərqli səhvlər edirsə, sonrakı ayrıca eksperiment həmin qrupların loss töhfələrini ayırmaqdır. [Loss hesablaması](../src/train.py) · [Spread konfiqurasiyası](../configs/unet_focal_spread.yaml)
5. **Qalibi təsdiqləmək.** Perspektivli variant və Standard modeli eyni üç seed üzrə müqayisə etmək. Hər seed üçün AP-new fərqini və ortasını vermək. Mümkündürsə eyni hadisəni göstərən xəritələri birlikdə təkrar seçərək qoşalaşdırılmış etibar intervalı hesablamaq. Yalnız şəkil identifikatoru varsa, şəkil səviyyəli intervalın hadisələrarası asılılığı tam əhatə etmədiyini qeyd etmək. Arxitektura, loss, checkpoint seçimi və hədd qərarları bağlandıqdan sonra ayrılmış test bölgüsünü bir dəfə qiymətləndirmək.
## Lab terminalında ilk müqayisə

```bash
cd ~/ndws-sanan
"$HOME/venv/bin/python" - <<'PY'
import numpy as np
from scipy.ndimage import distance_transform_edt
from src.constants import PREV_FIRE_IDX
from src.data import load_split
from src.metrics import best_f1_threshold, compute_metrics

x, y = load_split("val")
today = x[:, PREV_FIRE_IDX]
new_area = (today == 0) & (y.reshape(today.shape) != -1)
distance_score = np.zeros(today.shape, dtype=np.float32)
for i, tile in enumerate(today):
    fire = tile == 1
    if fire.any():
        distance_score[i] = 1 / (1 + distance_transform_edt(~fire))

print("model                  AP-new  F1-new  threshold")
def report(name, scores):
    threshold, f1 = best_f1_threshold(scores, y, valid=new_area)
    metrics = compute_metrics(scores, y, valid=new_area, threshold=threshold)
    print(f"{name:20s}  {metrics['auc_pr']:.4f}  {f1:.4f}  {threshold:.6f}")

report("distance", distance_score)
for run in ("unet_focal", "unet_focal_attention", "unet_focal_multiscale"):
    report(run, np.load(f"runs/{run}/val_pred.npy", mmap_mode="r"))
PY
```
