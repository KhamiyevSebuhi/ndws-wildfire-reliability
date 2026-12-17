# NDWS · H1.2

[English](comparison.md) · **Azərbaycanca**

Seçilmiş model **Base**. 43, 44 və 45 seed-ləri üzrə sigmoid skorlarının bərabər çəkili ortası. D15 ən dərin skip bağlantısında və bottleneck çıxışında 15% Dropout2d deməkdir. H1 yanğın maskasını və məsafəni 11 mühit kanalından ayrı emal edir.

Hər seed üçün ilk 10 epoch ərzində seçim AP-new maksimumu götürülüb. 1 252 seçim nümunəsində AP-new baza ansamblından aşağı düşməmək şərti ilə ən böyük uzaq AP-new seçilib. 625 nümunə əvvəlki işlərdə də müqayisə üçün istifadə olunub. Nəticələr müstəqil test sayılmır.

| Model | Seçim AP-new | Seçim uzaq | 625 AP | 625 AP-new | 625 uzaq | Uzaq fərq, bazaya görə 95% interval |
|---|---:|---:|---:|---:|---:|---|
| Base | 0.28552 | 0.23016 | 0.30840 | 0.26402 | 0.20585 | +0.00000 [+0.00000, +0.00000] |
| H1 | 0.28505 | 0.21765 | 0.31499 | 0.26884 | 0.20459 | -0.00126 [-0.01202, +0.01048] |
| Base_D15 | 0.28494 | 0.22703 | 0.30818 | 0.26108 | 0.20261 | -0.00323 [-0.01141, +0.00481] |
| H1_D15 | 0.28095 | 0.21677 | 0.29935 | 0.25579 | 0.19425 | -0.01159 [-0.02167, -0.00134] |

2 000 cüt bootstrap təkrarı nümunə üzrə hesablanıb. Hadisədaxili asılılıq və seed dəyişkənliyi intervalda nəzərə alınmır.

## Overfitting və seed dəyişkənliyi

Oxlar seçilmiş epoch-dan 10-cu epoch-a dəyişikliyi göstərir. Train loss əlavə say itkisini də ehtiva edir. Validation loss bütün 1 877 nümunədə hesablanır və seçim üçün istifadə edilmir.

| Model | Seed | Epoch | 625 uzaq | Train loss | Val loss | Seçim AP-new |
|---|---:|---:|---:|---|---|---|
| Base | 43 | 5 | 0.18040 | 0.01181 → 0.01057 | 0.01881 → 0.01977 | 0.27290 → 0.27050 |
| Base | 44 | 7 | 0.20701 | 0.01132 → 0.01063 | 0.01745 → 0.01875 | 0.27559 → 0.25819 |
| Base | 45 | 3 | 0.19469 | 0.01225 → 0.01064 | 0.01753 → 0.01870 | 0.27345 → 0.26129 |
| H1 | 43 | 5 | 0.21458 | 0.01191 → 0.01094 | 0.01758 → 0.01964 | 0.27724 → 0.26565 |
| H1 | 44 | 4 | 0.16431 | 0.01201 → 0.01089 | 0.01823 → 0.01865 | 0.26442 → 0.26297 |
| H1 | 45 | 9 | 0.19621 | 0.01122 → 0.01101 | 0.01852 → 0.01877 | 0.27138 → 0.25357 |
| Base_D15 | 43 | 8 | 0.18845 | 0.01126 → 0.01080 | 0.01800 → 0.01869 | 0.27383 → 0.26900 |
| Base_D15 | 44 | 4 | 0.20051 | 0.01193 → 0.01071 | 0.01768 → 0.01869 | 0.27148 → 0.25035 |
| Base_D15 | 45 | 7 | 0.17940 | 0.01150 → 0.01082 | 0.01868 → 0.01800 | 0.27053 → 0.25937 |
| H1_D15 | 43 | 5 | 0.19004 | 0.01188 → 0.01099 | 0.01734 → 0.01868 | 0.27187 → 0.26277 |
| H1_D15 | 44 | 4 | 0.18126 | 0.01205 → 0.01105 | 0.01808 → 0.01980 | 0.26844 → 0.25176 |
| H1_D15 | 45 | 4 | 0.18680 | 0.01214 → 0.01097 | 0.01780 → 0.01871 | 0.26663 → 0.25509 |
