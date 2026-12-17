# NDWS və FireComp · Sənan, U-Net

Seed 42 ilə eyni distance + auxiliary count U-Net və focal loss istifadə edilib. 14 979 NDWS train nümunəsinə 17 973 FireComp nümunəsi əlavə olunub. FireComp-da yalnız bugünkü yanğın maskası ölçülüb, 11 mühit kanalı neytral qiymətlər alıb. Qalan məlumat NDWS-dən gəlir. Test açılmayıb.

Əvvəlki 1 877 validation nümunəsi dəyişməyib. 1 252 nümunə checkpoint seçiminə ayrılıb. Qalan 625 nümunə ilə seçimdən sonrakı müqayisə aparılıb. Bunlar əvvəl də istifadə edilmiş validation nümunələridir. Əsas seçim AP-new ilə aparılır. Tam validation nəticələrinə seçim nümunələri daxildir.

AP bütün etibarlı piksellərə, AP-new bu gün yanğın görünməyən etibarlı piksellərə aiddir. Uzaq AP-new üçün bugünkü ocaqdan məsafə 5 pikseldən çoxdur. WSTS-in dörd günlük tarixçə şərti burada tətbiq edilmir. Xəbərdarlıqlar AP-new sahəsində skorların ən yüksək 1%-idir. Uzaq düzgün sütunu bu xəbərdarlıqların içində uzaq məsafədə düzgün tapılanların sayıdır.

NDWS və Mixed sıfırdan 30 epoch öyrədilib. NDWS_fine və Fine müvafiq olaraq NDWS və Mixed modellərinin seçilmiş çəkilərindən başlayıb, yalnız NDWS train-də 3 epoch 0.0001 öyrənmə sürəti ilə bütün qatları yeniləyib. Optimizer yenidən yaradılıb.

## holdout625

| Model | Epoch | AP | AP-new | Uzaq AP-new | Düzgün / xəbərdarlıq | Recall | Uzaq düzgün |
|---|---|---|---|---|---|---|---|
| NDWS | 6 | 0.301105 | 0.257669 | 0.198903 | 8043 / 24431 | 27.26% | 2862 |
| Mixed | 4 | 0.301420 | 0.256799 | 0.197257 | 7786 / 24431 | 26.39% | 2980 |
| NDWS_fine | 1 | 0.302825 | 0.258151 | 0.198614 | 8063 / 24431 | 27.33% | 3228 |
| Fine | 1 | 0.303581 | 0.257259 | 0.200508 | 7925 / 24431 | 26.86% | 3444 |

## val1877

| Model | Epoch | AP | AP-new | Uzaq AP-new | Düzgün / xəbərdarlıq | Recall | Uzaq düzgün |
|---|---|---|---|---|---|---|---|
| NDWS | 6 | 0.311944 | 0.269898 | 0.211179 | 24376 / 73420 | 29.34% | 8810 |
| Mixed | 4 | 0.317093 | 0.273313 | 0.215805 | 24317 / 73420 | 29.27% | 9689 |
| NDWS_fine | 1 | 0.312400 | 0.268492 | 0.207026 | 24288 / 73420 | 29.23% | 9579 |
| Fine | 1 | 0.319860 | 0.274615 | 0.218141 | 24614 / 73420 | 29.62% | 10852 |

## Təlim addımları və overfitting

Batch ölçüsü 16-dır. Tam olmayan son batch buraxılır. 30 epoch üçün NDWS-də 28 080, Mixed-də 61 770 batch var. 28 080 addım həddini keçməyən son tam Mixed epoch 13-dür (26 767 batch). Bu təxmini müqayisədir. Həmin həddə seçilmiş epoch 4, 625 nümunədə AP-new 0.256799.

Train loss əlavə say itkisini də ehtiva edir. Validation loss yalnız seqmentasiya itkisidir. Hər birinin zamanla dəyişməsi ayrıca şərh edilməlidir.

| Model | Seçilmiş epoch | Son epoch | Train loss (seçilmiş → son) | Val loss (seçilmiş → son) | Seçim AP-new (seçilmiş → son) |
|---|---|---|---|---|---|
| NDWS | 6 | 30 | 0.01158 → 0.00543 | 0.01821 → 0.03489 | 0.27683 → 0.21768 |
| Mixed | 4 | 30 | 0.01631 → 0.01244 | 0.01751 → 0.02951 | 0.28247 → 0.21881 |
| NDWS_fine | 1 | 3 | 0.01095 → 0.01063 | 0.01883 → 0.01875 | 0.27442 → 0.26588 |
| Fine | 1 | 3 | 0.01174 → 0.01137 | 0.01769 → 0.01762 | 0.28427 → 0.28097 |

## Fərqlər

625 nümunədən eyni indekslərlə 2 000 cüt bootstrap təkrarı. 95% interval yalnız hazır modellər üçün nümunə dəyişkənliyini əks etdirir. Yaxın və ya əlaqəli yanğın şəkilləri müstəqil olmaya bilər. Tək seed və çoxsaylı müqayisələr nəticənin şərhini məhdudlaşdırır.

| Metrik | Fərq | Δ | Aşağı | Yuxarı |
|---|---|---|---|---|
| new | Mixed-NDWS | -0.000869 | -0.012191 | +0.009575 |
| new | Fine-Mixed | +0.000460 | -0.005406 | +0.006624 |
| new | Fine-NDWS_fine | -0.000892 | -0.010541 | +0.008761 |
| new | Fine-NDWS | -0.000410 | -0.010557 | +0.008937 |
| far | Mixed-NDWS | -0.001646 | -0.019788 | +0.014790 |
| far | Fine-Mixed | +0.003250 | -0.006001 | +0.012215 |
| far | Fine-NDWS_fine | +0.001894 | -0.012576 | +0.016341 |
| far | Fine-NDWS | +0.001604 | -0.015620 | +0.017030 |
| all | Mixed-NDWS | +0.000315 | -0.008889 | +0.009051 |
| all | Fine-Mixed | +0.002161 | -0.002470 | +0.007005 |
| all | Fine-NDWS_fine | +0.000756 | -0.007137 | +0.008923 |
| all | Fine-NDWS | +0.002476 | -0.006406 | +0.010302 |

## Data yoxlaması

FireComp daxilində 17 931 unikal maska cütü var. 42 əlavə təkrar sətir saxlanılıb. NDWS train ilə 4, validation ilə 0 eyni FireComp maska cütü tapılıb. İlkin NDWS train və validation arasında 10 ortaq maska cütü var. Eyni maska cütü bütün kanalların və ya hadisənin eyni olduğunu sübut etmir. Bölünmə dəyişdirilməyib.

[FireComp](https://huggingface.co/datasets/justuskarlsson/FireComp) · [NDWS](https://arxiv.org/abs/2112.02447) · [CSV](comparison.csv) · [Məlumat yoxlaması](data.json)
