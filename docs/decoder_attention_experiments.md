# Decoder-də attention sınaqları

Müqayisə modeli beş günlük temporal attention U-Net-dir. Son decoder bloku 16 × 128 × 128 xüsusiyyət çıxarır, 1×1 konvolusiya isə hər pikselə bir logit verir. Bu sıra decoder-in həmin xüsusiyyətləri necə seçməli və birləşdirməli olduğunu ayrı-ayrı yoxlayır.

| Sıra | Hipotez | Dəyişiklik və nəzarət |
|---|---|---|
| 1 | Qonşu piksellərdən alınan lokal siqnal son decoder xüsusiyyətlərinin məkan üzrə çəkisini yaxşılaşdıra bilər. | 3×3 depthwise konvolusiya və hər yer üçün vahid residual gate. Son 1×1 proyeksiya qalır. Adi temporal U-Net ilə müqayisə edilir. |
| 2 | Xəritədən asılı kanal çəkiləri bəzi decoder xüsusiyyətlərini daha faydalı edə bilər. | Qlobal pooling və kiçik MLP ilə 16 kanal üçün ayrıca residual çəki. Lokal spatial gate əlavə edilmir. |
| 3 | Məkan və kanal çəkiləri bir-birini tamamlaya bilər. | İki gate eyni modeldə. Hər gate ayrıca və hər ikisi birlikdə müqayisə edilir. |
| 4 | Pikselə görə dəyişən qonşuluq diqqəti sadə spatial gate-dən daha yaxşı lokalizasiya verə bilər. | Son decoder-də kiçik 3×3 lokal query/key/value diqqəti. Eyni receptive field və oxşar parametr saylı, çəkisi girişdən asılı olmayan 3×3 nəzarət qatı ilə müqayisə edilir. |
| 5 | Son proyeksiyanı qonşuluqdan birbaşa bir logit çıxaran başlıqla əvəz etmək faydalı ola bilər. | Lokal attention qonşuların birkanallı dəyərlərini çəkili toplayır. Adi 1×1 və eyni 3×3 ölçülü sabit çıxış başlığı ilə müqayisə edilir. |
| 6 | Dəqiq məkan siqnalını daha əvvəl süzmək son decoder çıxışını çəkiləndirməkdən faydalı ola bilər. | Ən yüksək ayırdetməli skip bağlantısında attention gate. Son çıxışdakı gate ayrıca nəzarət kimi qalır. |

Hər mərhələ eyni 24 təlim və 12 validasiya hadisəsində, 20 epoch və eyni üç seed ilə müqayisə edilir. Əsas ölçü ümumi AP-new, əlavə ölçülər hadisə üzrə orta AP-new və müşahidə olunan aktiv yanğından 5 pikseldən uzaq zonanın ilk 1%-ində düzgün seçim sayıdır. WildfireSpreadTS-də 5 piksel nominal olaraq təxminən 1,9 km-dir. Əvvəlki 2020 testi bu mərhələdə model seçimi üçün işlədilmir. Yeni variantlar yalnız əvvəlcədən sabitlənmiş validasiya ölçüləri üzrə seçilir.

İlk qatda giriş `x`, çıxış isə `x * (1 + tanh(gate(x)))` olur. Gate-in son qatının çəkiləri sıfırla başlayır. Buna görə başlanğıcda U-Net eyni logitləri çıxarır. Sintetik yoxlama çıxışların eyniliyini və gate-in gradient aldığını təsdiqlədi. [Birinci sınağın çıxışı](../runs/wsts_temporal_pilot/decoder_spatial/summary.json)

Birinci sınaq üç seed-də 20 epoch tamamladı. Orta AP-new 0.1554-dən 0.1485-ə düşdü (−0.00688). Hər seed-də uzaq zonada eyni 10 045 piksel büdcəsində düzgün seçim azaldı (299 → 269, 201 → 177, 299 → 234). Lokal spatial gate bu konfiqurasiyada əsas variantı yaxşılaşdırmadı. Kanal sınağı üçün nəzarət olaraq ilkin temporal model saxlanılır.

İkinci sınaqda son decoder-in 16 kanalının hər biri məkan üzrə ortalanır. `Linear 16→4 → ReLU → Linear 4→16` hər xəritə üçün 16 çəki hesablayır. Hər kanalın çəkisi öz xəritəsində bütün piksellərə eyni tətbiq olunur. Son linear qatın sıfır başlanğıcı segmentasiya çıxışını ilkin temporal modellə eyni saxlayır. Parametrlərin qalan hissəsi, 20 epoch və üç seed eynidir. [Kanal sınağının nəticələri](../runs/wsts_temporal_pilot/decoder_channel/summary.json)

Kanal sınağı üç seed-də tamamlandı. Orta AP-new 0.1554-dən 0.1531-ə düşdü (−0.00234). AP-new hər seed-də aşağıdır. Eyni uzaq zona büdcəsində düzgün seçim 299 → 272, 201 → 181 və 299 → 267 oldu. Tək kanal qatı lokal spatial gate-dən daha yüksək AP-new verdi, amma ilkin temporal modeli keçmədi.

Üçüncü sınaqda əvvəl `DecoderChannelGate`, sonra `DecoderSpatialGate` işləyir. Sonda eyni 1×1 konvolusiya tətbiq olunur. Sintetik yoxlamada ilkin logitlər baza ilə eynidir və gradient hər iki qata çatır. Bu sınaq kanal → məkan sırasını yoxlayır. [Birləşmiş variantın nəticələri](../runs/wsts_temporal_pilot/decoder_combined/summary.json)

Üç seed üzrə birləşmiş variant 0.1459 AP-new aldı, baza ilə orta fərq −0.00958 oldu. Bu variant ayrı-ayrı məkan (0.1485) və kanal (0.1531) sınaqlarından da aşağı nəticə verdi. Uzaq top 1%-də fərq seed 42-də 299 → 279, seed 43-də 201 → 248, seed 44-də 299 → 215 oldu. Növbəti lokal Q/K/V sınağında baza kimi ilkin temporal model istifadə edilir.

Dördüncü sınaqda Q/K/V proyeksiyalarının hər biri 8 kanal çıxarır. Query konkret pikselin 3×3 qonşuluğundakı key-lərlə müqayisə edilir. Softmax yalnız xəritə daxilindəki qonşulara tətbiq olunur. Çəkili value-lar 16 kanala proyeksiya olunub decoder çıxışına residual əlavə edilir. Nəzarət variantı öyrənilən 3×3 konvolusiya və 1×1 proyeksiyadan ibarətdir. Əlavə parametr sayı müvafiq olaraq 552 və 499-dur. Hər iki proyeksiya sıfırdan başlayır və ilkin logitlər baza ilə eynidir. [Q/K/V nəticələri](../runs/wsts_temporal_pilot/decoder_local_qkv/summary.json) · [Konvolusiya nəzarəti](../runs/wsts_temporal_pilot/decoder_local_conv/summary.json)

Altı təlim tamamlandı. Üç seed üzrə orta AP-new baza üçün 0.1554, lokal Q/K/V üçün 0.1479, 3×3 konvolusiya üçün 0.1496 oldu. Q/K/V 3×3 nəzarəti yalnız seed 43-də keçdi. Uzaq zonanın eyni 10 045 piksel büdcəsində orta düzgün seçim sayı baza üçün 266.3, Q/K/V üçün 256.0 və konvolusiya üçün 249.3 oldu.

Beşinci sınaqda son 1×1 çıxış modulunu iki başlıqla əvəz edirik. Attention başlığı yerli query və key-lərlə 3×3 qonşuluqdakı birkanallı skorların çəkili ortasını hesablayır. Çıxış mərkəz skoru ilə çəkili orta arasındakı fərqi öyrənilən əmsalla tətbiq edir. Əmsal sıfırdan başlayır. Nəzarət başlığı 3×3 konvolusiyadır. Nəzarətin mərkəz çəkisi ilkin 1×1 çəkisindən götürülür və qonşu çəkilər sıfırdan başlayır. Başlıqların parametr sayı müvafiq olaraq 154 və 145-dir. İlkin çıxışların uyğunluğu, gradient və sərhəd maskası sintetik yoxlamadan keçdi. [Attention başlığı](../runs/wsts_temporal_pilot/decoder_head_attention/summary.json) · [Konvolusiya başlığı](../runs/wsts_temporal_pilot/decoder_head_conv/summary.json)

Altı təlim tamamlandı. Üç seed üzrə orta AP-new 1×1 baza üçün 0.1554, attention başlığı üçün 0.1508 və 3×3 başlıq üçün 0.1406 oldu. Attention hər üç seed-də 3×3 başlığı keçdi və hər üç seed-də ilkin 1×1 başlığın altında qaldı. Öyrənilən qarışdırma əmsalı seed-lər üzrə 0.172, 0.428, 0.484 oldu. Uzaq top 1%-də orta düzgün seçim sayı müvafiq olaraq 266.3, 262.3 və 249.3 oldu.

Altıncı sınaq ən yüksək ayırdetməli skip bağlantısını hədəfləyir. Həm 16 kanallı encoder skip-i, həm də 16 kanallı böyüdülmüş decoder çıxışı ayrı 1×1 proyeksiyalarla 8 kanala çevrilir. Cəmdən sonra ReLU və 1×1 proyeksiya hər piksel üçün residual çəkini verir. Yalnız encoder skip-i çəkiləndirilir, sonra decoder ilə concat edilir. Sıfır başlanğıcda ilkin model ilə logitlər eynidir. Sintetik yoxlamada gate yalnız tam ayırdetmədə çağırılıb və gradient alıb. [Skip sınağı](../runs/wsts_temporal_pilot/decoder_skip/summary.json)

Skip variantı üç seed üzrə 0.1529 orta AP-new aldı (baza 0.1554). Hadisə üzrə orta AP-new 0.1700-dən 0.1631-ə düşdü. Uzaq zonada eyni 10 045 piksel hesabına düzgün seçim seed 42-də 299 → 331, seed 43-də 201 → 228 və seed 44-də 299 → 306 oldu. Orta düzgün seçim 266.3-dən 288.3-ə qalxdı.

### Altı hipotezin yekunu

| Variant | Üç seed üzrə ümumi AP-new |
|---|---:|
| İlkin temporal attention + 1×1 çıxış | **0.1554** |
| Kanal gate | 0.1531 |
| Skip gate | 0.1529 |
| Lokal attention çıxış başlığı | 0.1508 |
| Lokal konvolusiya nəzarəti | 0.1496 |
| Spatial gate | 0.1485 |
| Lokal Q/K/V refinement | 0.1479 |
| Kanal → spatial gate | 0.1459 |
| 3×3 konvolusiya çıxış başlığı | 0.1406 |

Ümumi sıralama üçün ilkin modeli saxlayırıq. Uzaq zona məqsədi ayrıca götürüləndə skip gate validasiya namizədidir. Bu altı sınağın variantları 2020 testinə tətbiq edilməyib.
