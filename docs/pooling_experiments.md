# MaxPool, AvgPool və attention pooling

Beşgünlük temporal attention U-Net-in iki pooling yeri dəyişdirilir. Encoder tərəfdə yalnız ilk 128×128 → 64×64 keçid, temporal tərəfdə isə Q/K hesablamasından əvvəl 128×128 → 32×32 keçidi sınağa daxildir. Hər yerdə kernel və stride eyni qalır. İki yerdə MaxPool, AvgPool və attention pooling seçimlərini çarpazlaşdırırıq. Əvvəlki MaxPool/MaxPool modeli ilə birlikdə doqquz variant var.

| Hipotez | Əsas müqayisə |
|---|---|
| Encoder-in ilk keçidində güclü aktivasiya əvəzinə orta qiymət məkan kontekstini yaxşı qoruya bilər. | AvgPool/MaxPool və MaxPool/MaxPool |
| Encoder-də yerli öyrənilən çəkilər orta və maksimumdan faydalı ola bilər. | Attention/MaxPool, AvgPool/MaxPool və MaxPool/MaxPool |
| Temporal maskaya orta pooling tətbiq etmək lokal yanğın payını göstərir, lakin tək aktiv pikselin siqnalını zəiflədə bilər. | MaxPool/AvgPool və MaxPool/MaxPool |
| Temporal pooling-də öyrənilən çəkilər seyrək aktiv yanğınları qoruyaraq AP-new-i yaxşılaşdıra bilər. | MaxPool/Attention, MaxPool/AvgPool və MaxPool/MaxPool |
| İki pooling yerində edilən dəyişikliklər bir-birinin təsirini dəyişə bilər. | Dörd kombinasiyanı müvafiq tək dəyişikliklərlə eyni seed-lərdə müqayisə et |

Attention hər pooling pəncərəsində eyni kanalın dəyərləri və öyrənilən mövqe biası ilə softmax çəkisi hesablayır. Çıxış `max + tanh(mix) × (attention − max)` olur. Başlanğıcda `mix = 0` və çıxış MaxPool ilə eynidir. Temporal blokda pooling parametrləri beş gün arasında paylaşılır. Tək aktiv yanğın olan 4×4 sintetik pəncərədə AvgPool 0.0625, MaxPool və ilkin attention pooling 1 qaytardı.

Hər yeni variant 20 epoch və üç seed ilə öyrədilir. AP-new, hadisə üzrə orta AP-new və uzaq zonanın eyni 10 045 piksel büdcəsində düzgün seçim sayı 12 validasiya hadisəsində ölçülür. 2020 test dəsti bu sınaqda istifadə olunmur. [Nəticə cədvəli](../runs/wsts_temporal_pilot/pooling_comparison/summary.json)

24 yeni təlim tamamlandı. Aşağıdakı rəqəmlər üç seed-in ortasıdır.

| Encoder | Temporal | AP-new | Hadisə üzrə AP-new | Uzaq top 1% düzgün |
|---|---|---:|---:|---:|
| MaxPool | MaxPool | **0.15543** | 0.16997 | 266.3 |
| MaxPool | AvgPool | 0.15253 | 0.16871 | 276.3 |
| MaxPool | Attention | 0.15005 | 0.17296 | 249.7 |
| AvgPool | MaxPool | 0.15209 | 0.17151 | 285.7 |
| AvgPool | AvgPool | 0.15425 | **0.17419** | **295.3** |
| AvgPool | Attention | 0.15099 | 0.15681 | 225.0 |
| Attention | MaxPool | 0.15299 | 0.16503 | 270.7 |
| Attention | AvgPool | 0.15492 | 0.16975 | 250.7 |
| Attention | Attention | 0.15270 | 0.16420 | 287.3 |

Öyrənilən attention pooling bu sınaqda ümumi AP-new üzrə MaxPool bazasını keçmədi. AvgPool/AvgPool uzaq zonada orta hesabla 29 əlavə düzgün piksel tapdı və hadisə üzrə ortanı +0.00422 artırdı. Ümumi AP-new üzrə −0.00118 fərq var. Uzaq seçimlər seed 42-də 299 → 295, seed 43-də 201 → 265 və seed 44-də 299 → 326 oldu.
