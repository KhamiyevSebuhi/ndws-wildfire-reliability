# NDWS və FireComp üzərində BandGraph

Seed 42. Mixed modelinin 4-cü epoch çəkilərindən başlayaraq hər iki variantı 32 952 nümunə üzərində 3 epoch öyrətdik. U-Net üçün öyrənmə sürəti 0.0001, yeni qraf qatı üçün 0.001 oldu. Mixed -> NDWS variantında əlavə təlim yalnız NDWS üzərində aparıldı.

1 252 validation nümunəsində AP-new ilə epoch seçildi. Cədvəldə qalan 625 nümunənin nəticələri verilib. Uzaq sahə bugünkü ocaqdan 5 pikseldən çox məsafədədir. Dörd günlük tarixçə yoxdur. Test istifadə edilməyib.

| Model | Seçilən epoch | AP | AP-new | Uzaq AP-new | İlk 1%-də düzgün |
|---|---:|---:|---:|---:|---:|
| NDWS | 6 | 0.30111 | 0.25767 | 0.19890 | 8043/24431 |
| Mixed | 4 | 0.30142 | 0.25680 | 0.19726 | 7786/24431 |
| Mixed -> NDWS | 1 | 0.30358 | 0.25726 | 0.20051 | 7925/24431 |
| Mixed + 3 | 2 | 0.30390 | 0.25900 | 0.19967 | 7977/24431 |
| Mixed + BandGraph | 2 | 0.30392 | 0.25905 | 0.19983 | 7984/24431 |

## BandGraph fərqi və 95% interval

Eyni 625 nümunədən 2 000 dəfə cüt seçmə aparılıb. Hadisələr arasında asılılıq və fərqli seed-lərdən gələn qeyri-müəyyənlik ölçülməyib. Bu validation dəsti əvvəlki müqayisələrdə də istifadə edilib.

- Mixed + 3 ilə fərq (new) +0.00005 [-0.00012, +0.00024]
- Mixed + 3 ilə fərq (far) +0.00016 [-0.00009, +0.00045]
- Mixed ilə fərq (new) +0.00225 [-0.00478, +0.00984]
- Mixed ilə fərq (far) +0.00257 [-0.00952, +0.01474]
- Mixed -> NDWS ilə fərq (new) +0.00179 [-0.00326, +0.00692]
- Mixed -> NDWS ilə fərq (far) -0.00068 [-0.01009, +0.00861]

## Əlavə təlim

| Model | Epoch | Train loss | Validation loss | Seçim AP-new |
|---|---:|---:|---:|---:|
| Mixed + 3 | 1 | 0.015888 | 0.017196 | 0.283007 |
| Mixed + 3 | 2 | 0.015779 | 0.017799 | 0.283894 |
| Mixed + 3 | 3 | 0.015741 | 0.017315 | 0.273859 |
| Mixed + BandGraph | 1 | 0.015889 | 0.017200 | 0.283055 |
| Mixed + BandGraph | 2 | 0.015779 | 0.017797 | 0.283759 |
| Mixed + BandGraph | 3 | 0.015742 | 0.017309 | 0.273767 |
