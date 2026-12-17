# NDWS · Sənan v1 · Yaqub üçün yoxlama

[English](README.md) · **Azərbaycanca**

ZIP-i ayrıca qovluğa aç. Mövcud repoda heç bir faylı əvəz etmək lazım deyil. Terminalı açılmış NDWS_Sanan_v1 qovluğunda işə sal. Aşağıdakı əmrlərdə data yolunu öz NDWS data/processed qovluğunun tam yolu ilə əvəz et. Python 3.10+ istifadə et.

## 1. Saxlanmış proqnozları yoxla

Yalnız NumPy, val_x.npy və val_y.npy lazımdır. FireComp və WSTS istifadə olunmur.

```powershell
python -m pip install numpy
python check.py --data "D:/ndws/data/processed"
```

Reference check passed yazısı 625 nümunə üçün expected.json ilə uyğunluğu göstərir. Hər hansı uyğunsuzluq varsa məlumat fayllarının versiyasını, sırasını və SHA-256 dəyərlərini yoxla. manifest.json içində holdout_tiles sıfırdan başlayan indekslərdir. Tam validation üzrə ayrıca nəticə üçün aşağıdakı əmri işlət.

```powershell
python check.py --data "D:/ndws/data/processed" --mode validation
```

## 2. Çəkilərdən yenidən proqnoz yarat

PyTorch və train statistikalarından yaranmış stats.json lazımdır. GPU mühiti varsa onu aktivləşdir. CPU ilə də işləyir. CUDA-da dəstəklənəndə BF16, digər hallarda FP32 seçilir. GPU və PyTorch versiyası dəyişdikdə kiçik fərqlər mümkündür.

```powershell
python check.py --data "D:/ndws/data/processed" --infer --mode validation
```

output qovluğunda JSON və NPY yaranır. val_pred.npy tam 1 877 validation nümunəsi üçün [1877,64,64] float32 skordur. Hazır skora ikinci dəfə sigmoid tətbiq etmə. Üç modelin ayrıca sigmoid nəticələri bərabər çəkilərlə ortalanıb. Skorlar kalibrasiya edilmiş ehtimal deyil. manifest.json-da qalib model, çəkilər, epoch-lar, iki hədd dəsti və ölçmə indeksləri var. Model xam 12 NDWS kanalından normallaşdırılmış giriş və bugünkü yanğına yaxınlıq 1/(1+d) kanalı alır. İtki funksiyası və modelin təlim kodu src/train.py içindədir. YAML faylları təkrar təlim üçündür. Yenidən təlim üçün təmiz qovluqda data/processed altında train və val faylları, stats.json və requirements.txt asılılıqları lazımdır. Məsələn, python -m src.train --config seed_43.yaml. Seçilən çəkilər selected_by_ap_new/best.pt faylıdır.

## 3. Hesabatın şərhi

- all bütün məlum sabah etiketlərini əhatə edir. -1 nəzərə alınmır.
- new bu gün yanğın olmadığı məlum olan piksellərdir. far həmin piksellərdən bugünkü ən yaxın ocaqdan 5 pikseldən çox uzaqda olanları əhatə edir. Məsafə sonlu olmalıdır.
- auc_pr addım üzrə average precision-dır. Hər sahədə top 1% ayrıca seçilir. Bərabər skorlarda seed 42 istifadə olunur.
- F1, IoU, precision və recall üçün hər sahəyə ayrıca hədd tətbiq edilir. Bunlar eyni vaxtda bir xəritəyə tətbiq olunan üç hədd deyil. holdout və validation rejimləri 1 252 seçim nümunəsindən alınan sabit F1 hədlərini istifadə edir. 625 nümunə dəfələrlə inkişaf müqayisəsində istifadə olunub. Tam validation-a seçim nümunələri də daxildir.
- Test bu paket hazırlanarkən işlədilməyib. Yalnız komanda yekun testə qərar verdikdə --mode test seçimi test_x.npy və test_y.npy ilə çəkilərdən proqnoz yaradır. Bu rejimdə komanda benchmarkına uyğun tam validation üzrə əvvəlcədən dondurulmuş F1 hədləri işləyir. Testdə hədd seçilmir.
- comparison.az.md və comparison.json ilkin modelləri, Spatial Dropout sınaqlarını, seçim əsasını, hər seed üçün nəticələri və overfitting yoxlamasını saxlayır.
