# H1.1 · NDWS

Əsas müqayisə 43, 44 və 45 seed-ləridir. 42 ilkin sınaqdır. FireComp və test istifadə edilməyib. Hər cütdə eyni nümunələr və eyni təlim sırası var. Baza üçün 43 və 44 əvvəlki uyğun təlimlərdəndir. Əvvəlki 30 epoch-luq təlimlərdə seçilmiş çəkilərin ilk 10 epoch üzrə də ən yaxşı olduğu yoxlanıb.

1 252 NDWS validation nümunəsində ilk 10 epoch üzrə ən yüksək AP-new verən çəkilər seçilib. Qalan 625 nümunədə uzaq sahə bugünkü yanğından 5 pikseldən çox məsafədə olan, bu gün yanmayan və sabahın etiketi məlum olan piksellərdir. Dörd günlük tarixçə yoxdur.

Uzaq sahədə 2264467 pikselin 14411 ədədi sabah yanır. Son sütun bütün yeni sahədə ən yüksək skorlu 1% xəbərdarlıq içində uzaqda düzgün tapılanların sayıdır.

| Seed | Model | Epoch | AP | AP-new | Uzaq AP-new | Uzaq düzgün |
|---|---|---:|---:|---:|---:|---:|
| 42 | Base | 6 | 0.30111 | 0.25767 | 0.19890 | 2862 |
| 42 | H1 | 4 | 0.30733 | 0.26468 | 0.20965 | 3292 |
| 43 | Base | 5 | 0.29321 | 0.24726 | 0.18040 | 2527 |
| 43 | H1 | 5 | 0.30532 | 0.26514 | 0.21458 | 3808 |
| 44 | Base | 7 | 0.30766 | 0.26214 | 0.20701 | 3290 |
| 44 | H1 | 4 | 0.28607 | 0.23652 | 0.16431 | 2794 |
| 45 | Base | 3 | 0.29494 | 0.25238 | 0.19469 | 3263 |
| 45 | H1 | 9 | 0.30836 | 0.26321 | 0.19621 | 2871 |

## Cüt fərqlər

2 000 bootstrap təkrarında eyni 625 nümunədən bütün modellər üçün eyni indekslər çəkilib. Cədvəl seed-lər üzrə AP ortalamasını göstərir. İntervallar seed dəyişkənliyini və eyni hadisəyə aid nümunələr arasındakı asılılığı nəzərə almır. Validation əvvəl də istifadə edilib.

| Seed | Metrik | Baza | H1 | H1 − baza | 95% interval |
|---|---|---:|---:|---:|---|
| 42 | far | 0.19890 | 0.20965 | +0.01074 | [-0.01367, +0.03103] |
| 42 | new | 0.25767 | 0.26468 | +0.00701 | [-0.00665, +0.01955] |
| 43 | far | 0.18040 | 0.21458 | +0.03419 | [+0.01840, +0.04947] |
| 43 | new | 0.24726 | 0.26514 | +0.01788 | [+0.00465, +0.03141] |
| 44 | far | 0.20701 | 0.16431 | -0.04270 | [-0.05884, -0.02628] |
| 44 | new | 0.26214 | 0.23652 | -0.02562 | [-0.03556, -0.01556] |
| 45 | far | 0.19469 | 0.19621 | +0.00153 | [-0.01757, +0.02367] |
| 45 | new | 0.25238 | 0.26321 | +0.01083 | [-0.00186, +0.02605] |
| 43,44,45 | far | 0.19403 | 0.19170 | -0.00233 | [-0.01265, +0.00931] |
| 43,44,45 | new | 0.25393 | 0.25496 | +0.00103 | [-0.00633, +0.00955] |
| 42,43,44,45 | far | 0.19525 | 0.19619 | +0.00094 | [-0.00795, +0.00986] |
| 42,43,44,45 | new | 0.25486 | 0.25739 | +0.00253 | [-0.00389, +0.00921] |

## Overfitting yoxlaması

Oxlar seçilmiş epoch-dan 10-cu epoch-a dəyişimi göstərir. Train loss əlavə say itkisini də ehtiva edir. Validation loss yalnız seqmentasiyaya aiddir. İki itkinin səviyyəsi birbaşa müqayisə edilmir.

| Seed | Model | Train loss | Val loss | Seçim AP-new |
|---|---|---|---|---|
| 42 | Base | 0.01158 → 0.01082 | 0.01821 → 0.02071 | 0.27683 → 0.25526 |
| 42 | H1 | 0.01206 → 0.01090 | 0.01771 → 0.01881 | 0.27490 → 0.26184 |
| 43 | Base | 0.01181 → 0.01057 | 0.01881 → 0.01977 | 0.27290 → 0.27050 |
| 43 | H1 | 0.01191 → 0.01094 | 0.01758 → 0.01964 | 0.27724 → 0.26565 |
| 44 | Base | 0.01132 → 0.01063 | 0.01745 → 0.01875 | 0.27559 → 0.25819 |
| 44 | H1 | 0.01201 → 0.01089 | 0.01823 → 0.01865 | 0.26442 → 0.26297 |
| 45 | Base | 0.01225 → 0.01064 | 0.01753 → 0.01870 | 0.27345 → 0.26129 |
| 45 | H1 | 0.01122 → 0.01101 | 0.01852 → 0.01877 | 0.27138 → 0.25357 |
