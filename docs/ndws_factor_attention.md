# NDWS-də yanğına görə mühit faktorlarının attention sınağı

Bugünkü yanğın maskası lokal query kimi istifadə olunur. 11 digər giriş kanalı qruplu konvolusiya ilə ayrıca key və value xüsusiyyətlərinə çevrilir. Attention eyni məkan mövqeyində faktorlar üzrə softmax hesablayır. Çəkiləndirilmiş faktor xüsusiyyətləri birləşdirilir və proyeksiyadan sonra xam giriş kanalları ilə U-Net-ə verilir. Müqayisə variantı eyni value proyeksiyasını vahid çəkilərlə istifadə edir. Başlanğıcda attention çəkiləri də vahiddir. [Model](../src/models/factor_attention.py)

Hər variant üçün üç seed, 340 optimizer addımı, batch 16 və eyni 1 877 NDWS validasiya şəkli istifadə edildi. Run başına təlim dəstinin təxminən 36%-i görülür. Qiymətləndirmədə yeni yanğın sahəsinə aid etibarlı piksellər və bugünkü yanğından 5 pikseldən uzaq sahənin ayrıca top 1%-i istifadə olunur. [Sınaq kodu](ndws_factor_attention.py)

| Giriş və birləşdirmə | AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---|---:|---:|---:|
| Yalnız bugünkü yanğın maskası | 0.13649 | 21.55% | 9320 |
| Yanğın və faktorlar, birbaşa concat | 0.10399 | 20.55% | 2404 |
| Faktor proyeksiyası, sabit çəkili concat | 0.09551 | 19.65% | 1471 |
| Yanğın query-si ilə faktor attention | 0.09944 | 20.09% | 2542.7 |

Attention uyğun proyeksiyalı nəzarət variantının AP-new nəticəsini üç seed-dən ikisində keçdi. Bu qısa sınaqda ən yüksək orta AP-new və top 1% dəqiqliyi yalnız yanğın maskalı variant verdi. Nəticə NDWS validasiya dəstinə aiddir. [Tam nəticələr](../runs/ndws_factor_attention/summary.json)

## 1 020 addımlıq müqayisə

Birbaşa concat və faktor cross-attention modelləri eyni 12 giriş kanalı ilə sıfırdan üç seed üzrə 1 020 addım öyrədildi. Hər model eyni seed-ə uyğun pəncərə sırasını, batch 16, əvvəlki loss funksiyasını və 1 877 validasiya şəklini istifadə etdi. Büdcə 936 addımlıq bir tam epoch və növbəti epoch-un 84 addımını əhatə etdi. [Təkrar işlətmə kodu](ndws_factor_attention.py)

| Birləşdirmə | 340 addım AP-new | 1 020 addım AP-new | Top 1% dəqiqlik, 1 020 addım | Uzaq top 1% düzgün seçim, 1 020 addım |
|---|---:|---:|---:|---:|
| Birbaşa concat | 0.10399 | 0.19186 | 27.25% | 11842.3 |
| Faktor cross-attention | 0.09944 | 0.19191 | 26.72% | 12494.3 |

1 020 addımda ümumi AP-new ortaları arasında 0.00006 fərq oldu. Cross-attention uzaq sahənin top 1%-ində orta hesabla 652 əlavə düzgün piksel seçdi və bütün xəritənin top 1% dəqiqliyində 0.53 faiz bəndi geri qaldı. Bu müqayisə yalnız NDWS validasiya dəstində aparıldı. [Tam nəticələr](../runs/ndws_factor_attention/steps_1020/summary.json)

### NDWS test yoxlaması

1 020 addımlıq modellərin hazır çəkiləri 1 689 test şəklində qiymətləndirildi. Testdə model çəkiləri və seçim büdcəsi dəyişdirilmədi. [Qiymətləndirmə kodu](ndws_factor_attention.py)

| Birləşdirmə | AP-new | Bütün xəritədə top 1% dəqiqlik | Uzaq top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| Birbaşa concat | 0.20540 | 27.12% | 13.54% | 8290.3 |
| Faktor cross-attention | 0.21098 | 27.34% | 14.33% | 8778.0 |

Seed 42, 43 və 44 üçün cross-attention ilə uzaq sahədə düzgün seçim fərqi müvafiq olaraq +706, −51 və +808 oldu. Orta artım 487.7 piksel oldu. Ümumi AP-new fərqi müvafiq olaraq +0.02400, +0.00411 və −0.01137 oldu. [Tam nəticələr](../runs/ndws_factor_attention/steps_1020/test_summary.json)

## Modelin ayrı-ayrı mühit faktorlarına həssaslığı

Külək, temperatur, rütubət, NDVI və hündürlük qrupları növbə ilə təlim statistikasına görə normallaşdırılmış girişdə sıfırla əvəz edildi. Bu dəyər normallaşdırmadan əvvəlki təlim ortasına uyğundur. Yanğın maskası və digər faktorlar saxlanıldı. Hər iki model üç seed üzrə yenidən təlim keçmədən qiymətləndirildi. Testdə yoxlanılacaq faktor yalnız validasiyada cross-attention modelinin uzaq sahədə ən çox düzgün seçimi itirdiyi nəticəyə görə müəyyən edildi. Bu müdaxilə modelin həssaslığını ölçür. Faktorun fiziki təsirini ölçmək üçün ayrıca tədqiqat lazımdır. [Ablation kodu](ndws_factor_ablation.py)

| Validasiyada orta dəyərlə əvəz edilən faktor | Concat Δ AP-new | Cross-attention Δ AP-new | Concat uzaq top 1% Δ | Cross-attention uzaq top 1% Δ |
|---|---:|---:|---:|---:|
| Külək | −0.00107 | −0.00001 | −74.7 | +7.7 |
| Temperatur | −0.00663 | −0.00239 | −540.0 | −451.0 |
| Rütubət | −0.00083 | −0.00206 | −180.7 | −164.3 |
| Bitki örtüyü (NDVI) | −0.00144 | +0.00149 | −120.7 | −27.7 |
| Hündürlük | −0.00135 | −0.00091 | −6.0 | −345.3 |

Temperatur validasiya qaydasına əsasən ayrıca testdə yoxlandı. Temperatur kanalları orta dəyərlə əvəz ediləndə AP-new concat-da 0.00415, cross-attention-da 0.00166 düşdü. Uzaq sahənin top 1%-ində düzgün seçim sayı müvafiq olaraq 412 və 241.3 azaldı. Hündürlüyə həssaslıqdakı fərq validasiya müşahidəsidir. [Tam nəticələr](../runs/ndws_factor_ablation/summary.json)

### Hündürlük kanalının ayrıca test yoxlaması

1 689 test şəklində hündürlük kanalı normallaşdırmadan sonra sıfırla əvəz edildi. Orta AP-new concat-da 0.00216, cross-attention-da 0.00246 düşdü. Uzaq top 1% düzgün seçim sayı concat-da orta hesabla 41.7 artdı və cross-attention-da 101.3 azaldı. Cross-attention üzrə seed fərqləri +107, −288 və −123 oldu. Validasiyada bu modelin uzaq sahədəki orta itkisi daha böyük idi (345.3 piksel). Yoxlama yalnız hündürlük kanalını əhatə edir. [Tam nəticələr](../runs/ndws_factor_ablation/test_terrain.json)

### Hündürlük kanalının məkan düzülüşü

Hər şəklin hündürlük kanalı iki üsulla dəyişdirildi. Şəkil üzrə orta hündürlük bütün piksellərə tətbiq olunduqda yerli hündürlük fərqləri silinir. Yalnız hündürlük xəritəsi 180° döndərildikdə hündürlük dəyərləri və məkan quruluşu saxlanılır, amma yanğın və digər kanallarla uyğunluq dəyişir. Hər üsul eyni modellər və üç seed ilə həm validasiyada, həm də testdə ölçülür. [Ablation kodu](ndws_factor_ablation.py)

| Hündürlük kanalındakı dəyişiklik | Concat test Δ AP-new | Cross-attention test Δ AP-new | Concat test uzaq top 1% Δ | Cross-attention test uzaq top 1% Δ |
|---|---:|---:|---:|---:|
| Hər şəklin öz orta hündürlüyü | −0.00048 | −0.00063 | −20.0 | −36.7 |
| Hündürlük xəritəsini 180° döndərmək | −0.00005 | −0.00056 | −8.7 | −36.3 |
| Təlim dəstinin orta hündürlüyü | −0.00216 | −0.00246 | +41.7 | −101.3 |

Cross-attention-da hər şəklin orta hündürlüyünü qoruyan iki müdaxilə testdə hər üç seed üzrə uzaq düzgün seçimləri bir qədər azaltdı. Orta azalma bütün şəkillərin hündürlüyünü eyni təlim ortasına çəkməkdən kiçik idi. Bu, modelin şəkillər arasındakı hündürlük səviyyəsindən də istifadə etdiyinə işarədir. [Tam nəticələr](../runs/ndws_factor_ablation/terrain_spatial.json)

### Yamac və eniş istiqaməti ayrıca kanallar kimi

NDWS-in nominal 1 km şəbəkəsində xam hündürlükdən yamacın mailliyi və eniş istiqamətinin sətir və sütun komponentləri hesablanır. Düz səthlərdə istiqamət sıfır olur. Dörd variantda əvvəlki cross-attention modelinin girişləri, o cümlədən hündürlük, saxlanılır. U-Net-in ilk qatına əlavə edilən yamac və istiqamət kanallarının ilkin çəkiləri sıfırdır. Nəzarət variantında bu kanallar sıfır qalır. Hər variant eyni hazır checkpoint-dən üç seed üzrə təzə optimizer ilə 340 əlavə addım öyrədilir. Əlavə kanal variantı validasiya AP-new üzrə seçilib eyni addım büdcəsi olan nəzarət variantı ilə testdə yoxlanılır. [Təkrar işlətmə kodu](ndws_terrain_features.py)

| Cross-attention girişlərinə əlavə edilən kanal | Validasiya AP-new | Test AP-new | Test uzaq top 1% düzgün seçim |
|---|---:|---:|---:|
| Nəzarət, hündürlük saxlanılır | 0.22010 | 0.23059 | 8908.7 |
| Yamacın mailliyi | 0.22263 | 0.23429 | 8950.3 |
| Eniş istiqaməti | 0.22203 | — | — |
| Yamacın mailliyi və eniş istiqaməti | 0.22224 | — | — |

Yamacın mailliyi validasiya AP-new üzrə cüzi fərqlə seçildi. Test AP-new orta hesabla 0.00371, bütün xəritənin top 1% dəqiqliyi isə 28.93%-dən 29.11%-ə qalxdı. Uzaq top 1%-də düzgün piksel fərqi üç seed üzrə +296, −217 və +46 oldu. Eniş istiqaməti variantları yalnız validasiyada müqayisə edildi. [Tam nəticələr](../runs/ndws_terrain_features/summary.json)

### Külək və hündürlük fərqi ən yaxın yanğan pikselinə görə

Hər piksel üçün bugünkü yanğın maskasında ən yaxın aktiv piksel götürülür. Külək kanalı həmin yanğın pikselindən hədəf pikselə yönələn vektorla hədəf pikselindəki küləyin getdiyi istiqamətin uyğunluğunu külək sürəti ilə çəkiləndirir. İkinci kanal iki piksel arasındakı işarəli hündürlük fərqini məsafəyə bölür. Bu kanal birbaşa xətt üzrə iki son nöqtənin hündürlük fərqini göstərir. Hər variantda lokal yamacın mailliyi saxlanır. Hər iki istiqamət kanalı ayrı-ayrılıqda və birlikdə eyni başlanğıc checkpoint-lərindən üç seed üzrə 340 əlavə addımla öyrədilir. Əlavə kanal variantı validasiya AP-new üzrə seçilib əvvəlki maillik modeli ilə NDWS testində müqayisə edilir. [Təkrar işlətmə kodu](ndws_terrain_features.py)

| Maillik modelinə əlavə edilən kanal | Validasiya AP-new | Test AP-new | Test uzaq top 1% düzgün seçim |
|---|---:|---:|---:|
| Əlavə kanal yoxdur | 0.22263 | 0.23429 | 8950.3 |
| Külək uyğunluğu | 0.22595 | 0.23542 | 9066.3 |
| Məsafəyə bölünmüş işarəli hündürlük fərqi | 0.22218 | — | — |
| Hər iki kanal | 0.22283 | — | — |

Külək uyğunluğu validasiyada həm AP-new, həm də uzaq top 1% göstəricisində öndə oldu. Testdə ümumi AP-new 0.00112 və uzaq düzgün seçim sayı 116 artdı. Uzaq sahə fərqi üç seed üzrə +257, +124 və −33 oldu. [Tam nəticələr](../runs/ndws_terrain_features/alignment/summary.json)

### Külək uyğunluğu kanalının sıfırlanması və işarəsinin dəyişdirilməsi

Maillik və külək uyğunluğu ilə öyrədilmiş eyni üç checkpoint istifadə edilir. Bir halda yalnız törəmə külək uyğunluğu kanalı sıfırlanır. Digər halda həmin kanalın işarəsi çevrilir. İlkin külək istiqaməti və sürəti, yanğın maskası və digər faktorlar olduğu kimi qalır. Ümumi AP-new və 5 pikseldən uzaq top 1% göstəricilərinə əlavə olaraq məsafə aralıqları üzrə AP-new ayrıca ölçülür. [Sınaq kodu](ndws_wind_probe.py)

| Müdaxilə | Validasiya Δ AP-new | Validasiya uzaq top 1% Δ | Test Δ AP-new | Test uzaq top 1% Δ |
|---|---:|---:|---:|---:|
| Uyğunluq sıfırlanır | −0.00015 | −49.0 | −0.00029 | −19.7 |
| Uyğunluğun işarəsi çevrilir | −0.00042 | −115.3 | −0.00066 | −47.0 |

Hər iki müdaxilədə uzaq top 1% düzgün seçim sayı hər iki dəstdə üç seed-in hamısında azaldı. İşarənin çevrilməsi uzaq top 1% düzgün seçimini sıfırlamaqdan daha çox azaltdı. İşarə çevriləndə testdə 5–10 piksel aralığının AP-new-i 0.00121, 10 pikseldən uzaq aralığın AP-new-i 0.00108 düşdü. Bu sınaq yalnız törəmə kanalın hazır modeldəki rolunu ölçür. [Tam nəticələr](../runs/ndws_wind_probe/summary.json)

## Bir neçə aktiv yanğın mənbəyinə məkan üzrə attention

1. **Bir neçə mənbənin məlumatı faydalıdır.** Hər hədəf xanasında aktiv yanğın xanalarının xüsusiyyətlərini məsafəyə görə çəkiləndirib mövcud modelə əlavə et.
2. **Öyrənilən uyğunluq əlavə fayda verir.** Eyni məsafə çəkisinə hədəf xanasının query-si və aktiv xanaların key-ləri arasındakı uyğunluğu əlavə et.
3. **Külək mənbə seçimini yaxşılaşdırır.** Məsafə və öyrənilən uyğunluqla yanaşı hədəfdəki küləyin aktiv xanadan hədəfə doğru vektorla uyğunluğundan istifadə et.

64×64 girişdə 16×16 xana istifadə olunur. Mənbə üçün yalnız bugünkü yanğını olan xanalar seçilir. Dörd variant eyni maillik və külək uyğunluğu checkpoint-indən üç seed üzrə 340 əlavə addımla başlayır. Əlavə kontekst kanallarının ilkin çəkiləri sıfırdır. Əsas seçim meyarı 5 pikseldən uzaqda validasiyada ən azı 30% precision verən hədlər arasında maksimum recall-dur. Nəzarət və validasiyada seçilən namizədin hədləri testdə olduğu kimi istifadə olunur. [Təkrar işlətmə kodu](ndws_spatial_attention.py)

| Variant | Validasiyada uzaq recall, precision ≥30% | Validasiya AP-new |
|---|---:|---:|
| Nəzarət | 21.15% | 0.23280 |
| Məsafəyə görə çəkiləndirmə | 22.15% | 0.23288 |
| Məkan cross-attention | 21.51% | 0.23100 |
| Küləkli məkan cross-attention | 21.23% | 0.22995 |

Validasiyada seçilmiş məsafə variantı və nəzarət testdə müvafiq olaraq 25.01% və 25.57% uzaq precision, 24.75% və 24.21% uzaq recall verdi. Test PR əyrisində eyni 30% precision hədəfində uzaq recall nəzarətdə 20.71%, məsafə variantında 20.66% oldu. PR əyrisindəki bu göstərici təsviri müqayisədir. İstifadə edilən qərar hədləri validasiyada seçilib. [Tam nəticələr](../runs/ndws_spatial_attention/summary.json)

## Aktiv yanğının davam etməsi və yeni sahəyə yayılması üçün ayrı çıxışlar

Eyni U-Net decoder-i saxlanılır. Bugünkü maskada aktiv piksellər üçün davametmə logiti, digər piksellər üçün yayılma logiti istifadə olunur. Hər iki yeni çıxış əvvəlki tək çıxışın çəkiləri ilə başlayır. Tək çıxışlı nəzarət və iki çıxışlı variant eyni checkpoint-lərdən üç seed üzrə 340 əlavə addım və eyni focal loss ilə öyrədilir. Ümumi precision müqayisəsi validasiyada ən azı 55% recall verən hədlər üzrə aparılır. Uzaq sahədə validasiya precision hədəfi 30%-dir. Bu hədlər testdə dondurulur. Test PR əyrisində eyni hədəflər təsviri müqayisə üçün də göstərilir. [Təkrar işlətmə kodu](ndws_persistence_spread_heads.py)

| Test göstəricisi | Tək çıxış | İki çıxış |
|---|---:|---:|
| Ümumi precision, test PR əyrisində 55% recall hədəfi | 30.35% | 30.45% |
| Yeni sahə AP-new | 0.24610 | 0.24455 |
| Uzaq recall, test PR əyrisində 30% precision hədəfi | 20.71% | 20.55% |
| Ümumi precision, validasiyadan götürülmüş hədd | 23.18% | 23.30% |
| Ümumi recall, validasiyadan götürülmüş hədd | 66.70% | 66.66% |

Validadan götürülmüş hədddə iki çıxış orta hesabla təxminən 1 322 daha az yanlış xəbərdarlıq verdi. 1–5 piksel aralığında yanlış xəbərdarlıqlar təxminən 1 635 azaldı, bugünkü aktiv sahədə isə 325 artdı. Eyni recall hədəfində iki çıxışın precision üstünlüyü 0.10 faiz bəndi idi və uzaq recall artmadı. [Tam nəticələr](../runs/ndws_persistence_spread_heads/summary.json)

## Məsafəyə görə ayrı qərar hədləri

Tək çıxışlı modelin saxlanmış skorları istifadə olundu. Bugünkü aktiv sahə, 5 pikselə qədər yeni sahə və uzaq sahə üçün üç hədd validasiyada yanlış xəbərdarlıqları minimallaşdıraraq seçildi. Hər seed-də ümumi və uzaq düzgün seçim sayı tək həddin nəticəsindən aşağı düşə bilməzdi. Naməlum bugünkü maskada və aktiv yanğın müşahidə edilməyən şəkillərdə tək hədd saxlanıldı. Seçilmiş hədlər testə olduğu kimi tətbiq edildi. [Təkrar işlətmə kodu](ndws_distance_thresholds.py)

| Test göstəricisi | Tək hədd | Üç hədd |
|---|---:|---:|
| Ümumi precision | 23.18% | 23.50% |
| Ümumi recall | 66.70% | 66.34% |
| Uzaq precision | 24.47% | 19.21% |
| Uzaq recall | 25.01% | 29.45% |

Testdə ümumi yanlış xəbərdarlıqlar orta hesabla 4 332 azaldı. Yaxın yeni sahədə 16 055 azalma uzaq sahədəki 11 936 artımla qismən kompensasiya olundu. Təsviri test PR müqayisəsində 55% ümumi recall hədəfində precision 30.35%-dən 30.46%-ə qalxdı. [Tam nəticələr](../results/ndws_distance_thresholds.json)

### Uzaq precision və recall qorunduqda

Hədlər validasiyada ümumi recall, uzaq recall və uzaq precision tək həddin nəticəsindən aşağı düşmədən seçildi. Hər bölgənin müsbət skorlarına görə əvvəl 201, sonra 1 001 kvantil yoxlandı. İlk axtarış üç seed-də də tək həddi qaytardı. Daha sıx axtarış iki seed-də eyni həddi qaytardı. Digər seed-də validasiyada 36 daha az, testdə 722 daha çox yanlış xəbərdarlıq oldu. Üç seed üzrə orta test precision 23.18%-dən 23.15%-ə dəyişdi. Uzaq precision 24.47%, uzaq recall 25.01% olaraq qaldı. [Tam nəticələr](../results/ndws_distance_thresholds_precision_guard.json)

## Uzaqda yeni yanğın olan şəkillərin batch-də payı

NDWS təlim şəkillərinin 56.67%-ində bugünkü yanğından 5 pikseldən uzaqda ən azı bir yeni aktiv piksel var. Yeni variantda hər 16 şəkillik batch-in 12 şəklində bu xüsusiyyət var. Digər dörd şəkil qalan təlim dəstindən seçilir. Hər seed-də hər iki variant eyni 340 addım və 5 440 müxtəlif şəkil istifadə edir. Model, başlanğıc checkpoint-i və focal loss eynidir. Əsas metrik uzaq sahədə 30% precision hədəfində recall-dur. Validasiyadan götürülən hədlər testdə tətbiq edilir və test PR əyrisində eyni hədəf üzrə ayrıca təsviri müqayisə aparılır. [Təkrar işlətmə kodu](ndws_far_sampling.py)

| Göstərici | Adi seçim | 75% uzaq pozitiv şəkil |
|---|---:|---:|
| Təlimdə görülən uzaq pozitiv piksel | 60 016 | 81 855 |
| Validasiya AP-new | 0.23280 | 0.23565 |
| Test AP-new | 0.24610 | 0.23909 |
| Testdə uzaq top 1% düzgün seçim | 8825 | 9242 |
| Test PR əyrisində 30% uzaq precision hədəfində recall | 20.71% | 20.55% |

Test PR əyrisində uzaq recall fərqləri seed üzrə +2.62, +0.33 və −3.44 faiz bəndi oldu. Uzaq sahənin ən yüksək skorlu 1%-ində orta hesabla 417 əlavə düzgün seçim görüldü. 30% precision hədəfində uzaq recall artmadı və ümumi test AP-new 0.00701 düşdü. [Tam nəticələr](../runs/ndws_far_sampling/summary.json)

### Hər batch-də iki çətin uzaq mənfi nümunə

Yalnız təlim dəstində uzaqda yeni pozitiv pikseli olmayan şəkillər bir sabit checkpoint ilə qiymətləndirildi. Hər şəklin uzaq mənfi pikselləri arasındakı ən yüksək 32 skorun ortası götürüldü. Həmin ölçüyə görə ilk 25% çətin nümunə hovuzudur. Hər batch-də əvvəlki 12 uzaq pozitiv şəkil və onların yeri saxlanır. Dörd mənfi yuvadan ikisi çətin hovuzdan, ikisi qalan hovuzdan seçilir. Hər seed 340 addım və 5 440 fərqli şəkil istifadə edir. [Təkrar işlətmə kodu](ndws_hard_negative_sampling.py)

| NDWS test göstəricisi | Adi batch | 75% uzaq pozitiv, təsadüfi mənfilər | 75% uzaq pozitiv, iki çətin mənfi |
|---|---:|---:|---:|
| AP-new | 0.24610 | 0.23909 | 0.24370 |
| Uzaq top 1% düzgün seçim | 8825 | 9242 | 9114 |
| 30% uzaq precision hədəfində recall | 20.71% | 20.55% | 20.76% |
| 55% ümumi recall hədəfində precision | 30.35% | 30.06% | 30.12% |

Çətin mənfi seçim təsadüfi mənfilərlə müqayisədə test AP-new-i 0.00462 artırdı. Adi batch ilə müqayisədə uzaq recall artımı 0.05 faiz bəndi idi və test AP-new 0.00240 aşağı qaldı. Təsadüfi mənfi seçimlə cütləşdirilmiş uzaq recall fərqləri −1.28, −0.53 və +2.45 faiz bəndi oldu. [Tam nəticələr](../runs/ndws_hard_negative_sampling/summary.json)
