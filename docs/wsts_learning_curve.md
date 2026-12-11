# Yanğın hadisələrinin sayı və proqnoz keyfiyyəti

Beşgünlük U-Net ilk pilotda 24 yanğın hadisəsinin 134 zaman pəncərəsi ilə öyrədilib. Yeni təcrübələr ümumi sıralamanı və ən yüksək skorlu piksellərin seçimini ayrı izləyir.

| Sıra | Hipotez | Müqayisə |
|---|---|---|
| 1 | Daha çox fərqli yanğın hadisəsi yeni hadisələrdə AP-new-i artırır. | 24, 48 və 96 hadisə. Eyni model, optimizer addımı sayı və validasiya dəsti. |
| 2 | Öyrənmə üçün hadisələrin müxtəlifliyi eyni sayda yaxın tarixli pəncərədən daha dəyərlidir. | Eyni sayda pəncərə ilə daha çox hadisədən az gün və daha az hadisədən çox gün. Hadisələrin sayını və gün sayını ayrıca qeyd et. |
| 3 | Böyük və uzun hadisələrin təlimə həddən çox təsiri kiçik hadisələrdə nəticəni zəiflədir. | Təbii pəncərə tezliyi ilə hadisələri bərabər ehtimalla seçməyi müqayisə et. Həm ümumi, həm hadisə üzrə orta AP-new ölç. |
| 4 | Təlimdə ən yüksək skorlu yanlış pozitivlərə əlavə çəki vermək sabit büdcədə dəqiqliyi artırır. | Eyni data və modeli adi loss ilə və yüksək skorlu mənfi nümunələri daha çox çəkiləndirən loss ilə yoxla. Precision@top 1% əsas əlavə ölçüdür. |

İlk sınaq üçün 2019 və 2021-dən əvvəlki 12+12 hadisə saxlanır. Hər ildən əvvəl 12, sonra 24 yeni hadisə əlavə edilir. Hər hadisənin ortasına yaxın 14 ardıcıl müşahidədən əvvəlki pilotun eyni kəsik qaydası ilə zaman pəncərələri hazırlanır. Hadisə seçimi üçün sabit permutasiya istifadə olunur, təlim qruplarında təkrarlanan hadisələr yoxlanılır.

Hər ölçüdə standart beşgünlük U-Net sıfırdan üç seed üzrə **340 optimizer addımı və batch 8** ilə öyrədilir. Bütün batch-lar tamdır. Bu büdcə 24 hadisəlik əvvəlki pilotun addım sayına uyğundur. Bu sınaqda 24 hadisəlik model də yenidən öyrədilir ki, hər addımda eyni batch ölçüsü olsun. Böyük dəst daha az epoch keçir. Nəticə yalnız sabit optimizasiya büdcəsinin təsirini qiymətləndirir.

12 sabit 2018 validasiya hadisəsində AP-new, hadisə üzrə orta AP-new, precision@top 1% və 5 pikseldən uzaq sahədə top 1% düzgün seçimlər ölçülür. 2020 testi bu mərhələyə daxil edilmir. [Təkrar işlətmə kodu](wsts_learning_curve.py)

24 hadisəlik baza üç seed-də tamamlandı. Orta AP-new 0.15174, hadisə üzrə orta AP-new 0.15071 və precision@top 1% 17.33% oldu. [24 hadisəlik baza](../runs/wsts_learning_curve/events_24/summary.json)

48 seçilmiş hadisənin 47-si uyğun pəncərə verdi. Üç seed üzrə 285 təlim pəncərəsi ilə orta AP-new 0.15770, precision@top 1% 18.12%, uzaq top 1%-də orta düzgün seçim 318.3 oldu. 24 hadisəlik baza ilə eyni optimizer büdcəsində bu, AP-new-də +0.00596 və yüksək skorlarla seçimdə təxminən +0.79 faiz bəndidir. [48 hadisəlik nəticə](../runs/wsts_learning_curve/events_48/summary.json)

96 seçilmiş hadisənin 95-i uyğun pəncərə verdi. Üç seed üzrə 566 təlim pəncərəsi ilə orta AP-new 0.15497, hadisə üzrə orta AP-new 0.18784, precision@top 1% 17.69% və uzaq top 1%-də orta düzgün seçim 325.0 oldu. 48 hadisəlik ölçü ilə müqayisədə ümumi AP-new hər üç seed-də azaldı. Hadisələr üzrə orta AP-new və uzaq sahədə düzgün seçim sayı artdı. Sabit addım büdcəsində hadisə sayının artması ümumi AP-new-i ardıcıl yüksəltmədi. [96 hadisəlik nəticə](../runs/wsts_learning_curve/events_96/summary.json)

## Hipotez 2. Eyni sayda pəncərə ilə daha çox hadisə

Əvvəlki 24 hadisəlik modelin üç təlim nəticəsi baza kimi istifadə olunur. Müqayisə üçün 48-lik dəstdə uyğun pəncərə verən 47 hadisədən sabit seçim seed-i ilə 134 təlim pəncərəsi götürülür. Hər il üçün pəncərə sayı baza ilə eynidir. Seçim hər hadisəyə bir pəncərə verdikdən sonra mümkün olduqca hadisələr arasında bərabər davam edir. Hər pəncərədə model eyni beş günlük tarixçəni görür. Təlimdə seed-lər, addım sayı, batch ölçüsü və validasiya dəsti əvvəlki sınaqla eynidir. [Təkrar işlətmə kodu](wsts_event_diversity.py)

| Təlim hadisəsi | Pəncərə | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---:|---:|---:|---:|---:|---:|
| 24 | 134 | 0.15174 | 0.15071 | 17.33% | 259.7 |
| 47 | 134 | 0.15880 | 0.18345 | 18.21% | 319.0 |

AP-new üç seed-də də artdı. Artım 42, 43 və 44 üçün müvafiq olaraq +0.00057, +0.01230 və +0.00832 oldu. Hər iki qrupda 2019-dan 68, 2021-dən 66 pəncərə var. 47 hadisəlik qrupda hər hadisədən 1–4 pəncərə götürülüb. Nəticə tək pəncərə seçiminə və 12 validasiya hadisəsinə əsaslanır. [Tam nəticələr](../runs/wsts_event_diversity/summary.json)

## Hipotez 3. Hadisələrin bərabər ehtimalla seçilməsi

Hər iki variant eyni 47 hadisənin 285 pəncərəsi ilə üç seed üzrə 340 addım və batch 8 istifadə edir. Birinci variantda hər pəncərənin seçilmə ehtimalı bərabərdir. İkinci variantda bütün hadisələrin seçilmə ehtimalı bərabərdir və hər hadisənin daxilində pəncərələr eyni ehtimalla seçilir. Hər iki variant təkrar seçməyə imkan verir. Əlavə göstərici kimi 12 validasiya hadisəsi arasında yeni yanğın etiketi olan piksel sayı ən aşağı olan altı hadisənin orta AP-new dəyəri ölçülür. Bu qrup sahənin pəncərələrdəki müşahidəsinə əsaslanır. [Təkrar işlətmə kodu](wsts_event_sampling.py)

| Seçim qaydası | AP-new | Hadisə üzrə orta AP-new | Ən az yeni yanğın pikseli olan 6 hadisədə orta AP-new | Top 1% dəqiqlik |
|---|---:|---:|---:|---:|
| Bərabər pəncərə ehtimalı | 0.15056 | 0.18203 | 0.17558 | 17.68% |
| Bərabər hadisə ehtimalı | 0.15118 | 0.18541 | 0.18143 | 17.81% |

Bərabər hadisə seçimi ümumi AP-new-i orta hesabla 0.00062 artırdı və üç seed-dən birində yaxşılaşdı. Ən az yeni yanğın pikseli olan altı hadisədə orta artım 0.00585 oldu və üç seed-dən ikisində yaxşılaşma görüldü. Hər iki variantın ümumi AP-new nəticəsi ikinci hipotezdəki 47 hadisə və 134 pəncərə ilə alınan 0.15880-dən aşağıdır. [Tam nəticələr](../runs/wsts_event_sampling/summary.json)

## Hipotez 4. Yüksək skor alan mənfi piksellərin çəkisi

İkinci sınaqdakı 47 hadisədən seçilmiş eyni 134 pəncərə istifadə olunur. Hər təlim batch-ində mənfi piksellər arasından ən yüksək logit alanlar seçilir. Say etibarlı piksellərin 1%-idir və mənfi piksellərin sayı ilə məhdudlaşır. Seçilən mənfi piksellərin BCE çəkisi 4-ə qaldırılır. Hər seed üçün həmin təlim dəsti və 340 addımla əvvəldən öyrədilmiş BCE modeli baza kimi istifadə olunur. Əsas göstərici validasiya üzrə precision@top 1%-dir. [Təkrar işlətmə kodu](wsts_hard_negatives.py)

| Loss | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| BCE | 0.15880 | 0.18345 | 18.21% | 319.0 |
| Yüksək skorlu mənfi piksellərə 4× çəki | 0.13724 | 0.15701 | 16.67% | 261.7 |

Top 1% dəqiqlik orta hesabla 1.54 faiz bəndi azaldı. 42-ci seed-də 10 530 seçim arasında bir əlavə düzgün piksel tapıldı. 43 və 44-də dəqiqlik aşağı düşdü. Bu konfiqurasiya üçün baza BCE daha yaxşı nəticə verdi. [Tam nəticələr](../runs/wsts_hard_negatives/summary.json)

## 2020 test nəticəsi

Əvvəlki pilotda istifadə olunan iki ayrı 2020 nümunəsində üç təlim variantının saxlanmış modelləri qiymətləndirildi. İki nümunədə 48 hadisə seçilmişdi və 47-si uyğun pəncərə verdi. Birləşmiş dəstdə 307 pəncərə var. Cədvəldə birləşmiş test üzrə üç seed-in ortası göstərilir. [Təkrar işlətmə kodu](wsts_learning_curve_test.py)

| Təlim hadisəsi | Təlim pəncərəsi | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---:|---:|---:|---:|---:|---:|
| 24 | 134 | 0.13332 | 0.12613 | 17.82% | 1474.7 |
| 47 | 134 | 0.13356 | 0.13667 | 17.99% | 1790.7 |
| 47 | 285 | 0.13384 | 0.13264 | 18.18% | 1666.3 |

Eyni 134 pəncərə ilə daha çox hadisə istifadə edildikdə birləşmiş AP-new cüzi dəyişdi. Hadisə üzrə orta AP-new 0.01054 artdı və uzaq sahənin top 1%-ində orta hesabla 316 əlavə düzgün piksel seçildi. Bu uzaq sahə göstəricisi hər iki 2020 nümunəsində yaxşılaşdı. [Tam nəticələr](../runs/wsts_learning_curve_test/summary.json)

## Optimizer addımı sayının təsiri

47 hadisə və 285 pəncərədən ibarət dəst, eləcə də 95 hadisə və 566 pəncərədən ibarət dəst eyni üç seed üzrə sıfırdan 680 addım öyrədildi. Hər dəstdə model, batch ölçüsü, öyrənmə sürəti və 12 validasiya hadisəsi 340 addımlıq sınaqdakı kimidir. Nəticələr son addımdakı modellər üzrə ölçüldü. [Təkrar işlətmə kodu](wsts_learning_curve.py)

| Təlim hadisəsi | Optimizer addımı | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---:|---:|---:|---:|---:|---:|
| 47 | 340 | 0.15770 | 0.17998 | 18.12% | 318.3 |
| 47 | 680 | 0.16062 | 0.19404 | 18.76% | 311.7 |
| 95 | 340 | 0.15497 | 0.18784 | 17.69% | 325.0 |
| 95 | 680 | 0.15757 | 0.18981 | 18.21% | 332.7 |

Hər iki dəstdə AP-new üç seed-dən ikisində artdı. 680 addımda ümumi AP-new 47 hadisəlik dəstdə daha yüksək oldu. Uzaq sahədə ən çox düzgün seçim 95 hadisəlik dəstdə alındı. 680 addımlıq modellər üzrə bu müqayisə 2018 validasiya dəstində aparılıb. [47 hadisə, 680 addım](../runs/wsts_learning_curve/events_48_steps_680/summary.json) · [95 hadisə, 680 addım](../runs/wsts_learning_curve/events_96_steps_680/summary.json)

### 2020 testində optimizer addımı sayının təsiri

Eyni iki 2020 nümunəsi istifadə olundu. Birləşmiş dəstdə 47 hadisə və 307 pəncərə var. 47 hadisəlik, 340 addımlıq model üçün həmin dəstdəki əvvəlki nəticə istifadə olundu. Digər üç variant saxlanmış modellərdən qiymətləndirildi.

| Təlim hadisəsi | Optimizer addımı | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---:|---:|---:|---:|---:|---:|
| 47 | 340 | 0.13384 | 0.13264 | 18.18% | 1666.3 |
| 47 | 680 | 0.13020 | 0.14237 | 18.13% | 1669.7 |
| 95 | 340 | 0.14511 | 0.13567 | 18.69% | 1622.0 |
| 95 | 680 | 0.13646 | 0.14103 | 18.42% | 1698.3 |

680 addımda hər iki təlim dəsti üçün hər iki 2020 nümunəsində ümumi AP-new azaldı və hadisə üzrə orta AP-new artdı. 95 hadisəlik modelin 340 addımlıq versiyası bu müqayisədə ümumi AP-new və top 1% dəqiqlik üzrə öndədir. [Tam nəticələr](../runs/wsts_learning_curve_test/optimizer_steps/summary.json)

## Üç seed-in yayılma xəritələrinin ortalaması

95 hadisə ilə 340 addım öyrədilmiş 42, 43 və 44 seed-lərinin piksel skorları eyni çəki ilə ortalandı. Müqayisə üçün hər modelin ayrıca ölçülmüş metriklərinin ortası istifadə olundu. Heç bir çəki optimallaşdırılmadı. Bu model variantı əvvəlki 2020 nəticəsinə əsasən seçildiyi üçün eyni 2020 nümunəsində aparılan ensemble qiymətləndirməsi pilot xarakterlidir. [Təkrar işlətmə kodu](wsts_seed_ensemble.py)

| Dəst | Üç modelin orta AP-new-i | Ensemble AP-new | Üç modelin orta top 1% dəqiqliyi | Ensemble top 1% dəqiqliyi |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.15497 | 0.15861 | 17.69% | 17.81% |
| 2020, ilk nümunə | 0.13642 | 0.14195 | 18.19% | 18.46% |
| 2020, əlavə nümunə | 0.15541 | 0.15941 | 18.96% | 19.32% |
| 2020, birləşmiş | 0.14511 | 0.14993 | 18.69% | 19.00% |

Birləşmiş testdə ensemble orta fərdi nəticəyə görə top 1%-də təxminən 150 əlavə doğru piksel tapdı. Uzaq sahənin ayrıca top 1%-ində artım 118 düzgün seçim oldu. Ən yüksək fərdi test AP-new 0.15229 idi. [Tam nəticələr](../runs/wsts_seed_ensemble/summary.json)

### Əvvəllər qiymətləndirilməmiş 2020 hadisələri

Arxivdə eyni sabit seçimin növbəti 24 hadisəsi götürülür. Skript əvvəlki iki test nümunəsi ilə hadisə identifikatorlarını tutuşdurur. Ensemble-in bərabər çəkiləri və üç model əvvəlcədən müəyyən edilib. Tək model üçün müqayisə 2018 validasiyasında ən yüksək AP-new nəticəsinə malik seed üzərindən aparılır. Bu sınaq eyni arxiv və ilin ayrıca hadisələrini əhatə edir. [Qiymətləndirmə kodu](wsts_seed_ensemble.py)

Yeni dəstdə 24 ayrı hadisənin hamısı uyğun pəncərə verdi. 145 pəncərədə 11 945 yeni yanğın pikseli var. Aşağıdakı müqayisədə tək model üçün validasiyada seçilən seed 44 istifadə olunub.

| Model | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| Üç fərdi modelin ortası | 0.13039 | 0.09927 | 16.75% | 1459 |
| Seed 44 | 0.14052 | 0.10044 | 18.04% | 1482 |
| Bərabər çəkili ensemble | 0.13388 | 0.10150 | 16.91% | 1594 |

Ensemble ümumi AP-new və top 1% dəqiqlikdə fərdi modellərin ortasını keçdi. Seed 44 eyni iki göstəricidə öndə qaldı. Uzaq sahənin top 1%-ində ensemble seed 44-dən 112 daha çox düzgün piksel seçdi. [Tam nəticələr](../runs/wsts_seed_ensemble/confirmation_summary.json)

Uzaq sahələr üçün hər modelin bütün test dəstində seçdiyi top 1% piksellər hadisələr üzrə sayıldı. Ensemble səkkiz hadisədə daha çox, üç hadisədə daha az düzgün piksel seçdi. Qalan 13 hadisədə düzgün seçim sayı eyni idi. Ən böyük üç müsbət fərq +52, +36 və +28 piksel oldu. Bu üç hadisə çıxıldıqda və ilkin seçimlər sabit saxlanıldıqda qalan hadisələrin cəmi −4 piksel oldu. Nəticə uzaq sahələr üçün fərqli seçim davranışı göstərir. Bu hədəf etiketləri peykdə aşkarlanan aktiv yanğını göstərir və ayrı-ayrı hadisələrdə uzaq aşkarlanmanın fiziki səbəbini müəyyən etmir. [Hadisə üzrə nəticələr](../runs/wsts_seed_ensemble/confirmation_summary.json) · [WildfireSpreadTS](https://papers.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html)

Növbəti müqayisə üçün tək model, tam ensemble və məsafədən asılı birləşdirmə eyni şərtlərlə ölçülə bilər. Məsafə qaydası validasiyada seçilməli, yeni il və ya coğrafi bölgədə dondurulmuş modellər qiymətləndirilməlidir. Ümumi AP-new, hadisə üzrə orta AP-new və uzaq sahələrdə sabit seçim büdcəsi birlikdə göstərilməlidir. WSTS+ əlavə illər və daha geniş coğrafiya təqdim edir. [WildfireSpreadBench](https://arxiv.org/abs/2609.22191) · [WSTS+](https://ieeexplore.ieee.org/abstract/document/11492605)

## İkinci hipotezin üç yeni pəncərə seçimi ilə təkrarı

Eyni 47 hadisədən üç yeni 134 pəncərəlik dəst seçilir. Hər dəstdə 2019-dan 68, 2021-dən 66 pəncərə götürülür və hər hadisə ən azı bir pəncərə verir. Hər seçim üç model seed-i üzrə 340 addım öyrədilir və mövcud 24 hadisəlik nəticələrlə seed üzrə cütləşdirilir. Qiymətləndirmə eyni 2018 validasiya dəsti və əvvəllər qiymətləndirilmiş 47 hadisəlik 2020 dəsti üzərində aparılır. Uzaq sahələrdə hər model üçün əvvəlki qlobal top 1% büdcəsi saxlanır və düzgün seçimlər hadisələr üzrə sayılır. [Təkrar işlətmə kodu](wsts_event_diversity_repeat.py)

| Pəncərə seçimi | Validasiya AP-new | 2020 AP-new | 2020 hadisə üzrə orta AP-new | Uzaq sahədə düzgün seçim fərqi |
|---|---:|---:|---:|---:|
| 24 hadisəlik baza | 0.15174 | 0.13332 | 0.12613 | 0 |
| İlk 47 hadisəlik seçim | 0.15880 | 0.13356 | 0.13667 | +316.0 |
| 2027 seed-i ilə seçim | 0.15137 | 0.11048 | 0.12185 | +119.7 |
| 2028 seed-i ilə seçim | 0.14558 | 0.12070 | 0.12741 | −220.7 |
| 2029 seed-i ilə seçim | 0.14060 | 0.13819 | 0.13424 | −129.7 |
| Üç yeni seçimin ortası | 0.14585 | 0.12312 | 0.12783 | −76.9 |

Doqquz yeni təlimin üçündə uzaq sahədə düzgün seçim sayı baza ilə müqayisədə artdı. Doqquz nəticənin ortasında 47 test hadisəsindən 13-də düzgün seçim sayı artdı, 25-də azaldı, 9-da eyni qaldı. İlk pəncərə seçimində ölçülən +316 artım üç yeni seçim boyunca davamlı təkrarlanmadı. Hadisə üzrə orta AP-new-də kiçik orta artım müşahidə olundu. [Tam nəticələr](../runs/wsts_event_diversity_repeat/summary.json)

## Pəncərələrin hadisə daxilində zamana görə seçilməsi

Əvvəlki üç təsadüfi seçimin hər birində hadisə üzrə pəncərə sayı olduğu kimi saxlanır. Uyğun pəncərələr tarix sırasına qoyulur, bərabər ölçüyə yaxın qruplara bölünür və hər qrupun ortasındakı pəncərə seçilir. Tarix sırası arxivdən götürülmüş 14 günlük kəsikdəki uyğun pəncərələrə aiddir. Model seed-ləri, 340 addım və qiymətləndirmə dəstləri əvvəlki sınaqla eynidir. [Təkrar işlətmə kodu](wsts_event_diversity_repeat.py)

| Seçim qaydası | Validasiya AP-new | 2020 AP-new | 2020 hadisə üzrə orta AP-new | 2020 top 1% dəqiqlik | Uzaq sahədə düzgün seçim |
|---|---:|---:|---:|---:|---:|
| Təsadüfi | 0.14585 | 0.12312 | 0.12783 | 17.14% | 1397.8 |
| Tarix sırasına bərabər yayılmış | 0.13934 | 0.11619 | 0.11908 | 16.42% | 1217.3 |

Tarix üzrə seçim 2020 testində doqquz cüt müqayisədən dördündə AP-new-i yüksəltdi. Ümumi orta AP-new 0.00694, uzaq sahənin top 1%-ində düzgün seçim sayı isə 180.4 azaldı. Hər cütdə hadisə üzrə pəncərə saylarının eyni olduğu təsdiqləndi. [Tam nəticələr](../runs/wsts_event_diversity_repeat/time_stratified/summary.json)

## Məsafəyə görə tək model və ensemble skorlarının birləşdirilməsi

95 hadisə və 340 addımlıq modellər əsas götürüldü. Tək model üçün 2018 validasiyasında ən yüksək AP-new verən seed 44 seçildi. Bugünkü yanğından 5 pikselə qədər tək modelin skoru saxlanıldı. Daha uzaq sahələrdə ensemble çəkisi 0, 0.25, 0.5, 0.75 və 1 olaraq yoxlanıldı. Qayda yalnız 2018 validasiyasındakı nəticələrə əsasən seçildi. AP-new tək modeldən 0.002-dən çox aşağı düşmədiyi variantlar arasından uzaq sahənin top 1%-ində ən çox düzgün piksel tapan çəki götürüldü. Bu çəki 1 oldu. [Təkrar işlətmə kodu](wsts_distance_blend.py)

| Dəst | Tək model AP-new | Tam ensemble AP-new | Birləşdirilmiş AP-new | Uzaq top 1%-də tək model → birləşdirilmiş |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.16178 | 0.15861 | 0.16226 | 311 → 334 |
| 2020, əvvəlki 47 hadisə | 0.15229 | 0.14993 | 0.15321 | 1638 → 1740 |
| 2020, ayrıca 24 hadisə | 0.14052 | 0.13388 | 0.14127 | 1482 → 1594 |

Uzaq sahənin top 1%-i ayrıca sıralandıqda birləşdirilmiş xəritə tam ensemble ilə eyni nəticəni verir, çünki uzaq piksellərin skorları eynidir. Bütün sahə üzrə top 1% dəqiqlik 47 hadisəlik dəstdə 18.61%-dən 18.68%-ə qalxdı, 24 hadisəlik dəstdə 18.04%-dən 17.95%-ə düşdü. Hər iki 2020 dəsti əvvəlki araşdırmada istifadə olunub. [Tam nəticələr](../runs/wsts_distance_blend/summary.json)

### WSTS+ 2022 yoxlaması

2022 arxivindən 14 ardıcıl müşahidəsi olan 103 hadisə arasından sabit seed ilə 24 hadisə seçildi. Onlardan 20-si eyni WildfireSpreadTS ön emalı ilə uyğun təlim tarixçəsi və hədəf verən 84 test pəncərəsi yaratdı. Yalnız aktiv yanğın maskası oxundu. Əvvəlki modellər və 5 piksel həddi istifadə edildi. [WSTS+ məqaləsi](https://arxiv.org/abs/2502.12003) · [Qiymətləndirmə kodu](wsts_plus_external.py)

| Model | AP-new | Hadisə üzrə orta AP-new | Top 1% dəqiqlik | Uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| Tək model, seed 44 | 0.04512 | 0.08909 | 4.13% | 131 |
| Tam ensemble | 0.05113 | 0.09569 | 4.06% | 129 |
| Məsafəyə görə birləşdirmə | 0.04523 | 0.08963 | 4.15% | 129 |

Uzaq sahələrdə birləşdirmə iki hadisədə daha çox, iki hadisədə daha az düzgün piksel seçdi. Qalan 16 hadisədə düzgün seçim sayı eyni idi. Bu nümunə 2020-də müşahidə olunan uzaq sahə qazancını təkrarlamadı. [Tam nəticələr](../runs/wsts_plus_2022/summary.json)

## Külək uyğunluğu kanalının 2022-ci ilə keçidi

NDWS-dəki külək uyğunluğu ideyası WSTS məlumatına uyğunlaşdırılır. Hər iki WSTS U-Net modelində beş günlük yanğın maskası, bugünkü yanğına məsafə, eyni günün arxiv külək vektorunun iki komponenti və külək məlumatının etibarlılıq maskası istifadə olunur. Əlavə variantda külək vektoru ən yaxın aktiv yanğın pikselindən hədəf pikselə doğru vahid vektora proyeksiya edilir. Nəzarət modelində həmin yerə sıfır verilir. 2019 və 2021-dəki 48 seçilmiş hadisə təlim üçün, 2018-dəki 12 hadisə validasiya üçün, əvvəlki WSTS+ nümunəsinin 2022 hadisələri test üçün istifadə olunur. Hər variant üç seed, batch 8 və 340 optimizer addımı ilə öyrədilir. Bu müqayisə eyni günün arxiv məlumatına əsaslanır. [WSTS+ məqaləsi](https://arxiv.org/abs/2502.12003) · [Kanal sırası](https://github.com/slahrichi/WildfireSpreadTS/blob/main/src/dataloader/FireSpreadDataset.py#L507) · [Təkrar işlətmə kodu](wsts_wind_transfer.py)

| Variant | Validasiya AP-new | 2022 AP-new | 2022 hadisə üzrə orta AP-new | 2022 uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| Külək vektoru | 0.13894 | 0.06005 | 0.10179 | 116.7 |
| Külək vektoru və yanğına görə uyğunluq | 0.13381 | 0.06273 | 0.09726 | 134.0 |

Təlimə 47 hadisədən 285 pəncərə, 2022 testinə 20 hadisədən 84 pəncərə daxil oldu. 2022-də ümumi AP-new və uzaq düzgün seçimlər üç seed-in hər birində artdı. Uzaq top 1% düzgün seçim fərqləri +8, +23 və +21 oldu. Hadisələr üzrə orta AP-new isə azaldı. Külək piksel örtüyü təlimdə 99.46%, validasiyada 89.32%, 2022 testində 98.55% idi. [Tam nəticələr](../runs/wsts_wind_transfer/summary.json)

### Dondurulmuş külək modellərinin 2023 yoxlaması

WSTS+ arxivində 14 ardıcıl müşahidəsi olan 68 hadisə arasından 24 ədəd 2023 hadisəsi sabit seed ilə seçilir. 2022 müqayisəsində istifadə olunan altı checkpoint və eyni günlük külək emalı saxlanılır. Hər iki variant yeni il üzrə AP-new, hadisələr üzrə orta AP-new və uzaq top 1% seçimləri ilə qiymətləndirilir. [Təkrar işlətmə kodu](wsts_wind_replication.py)

2023-də seçilmiş 24 hadisədən 23-ü qiymətləndirməyə 133 pəncərə verdi. Külək örtüyü 99.98% idi. Rəqəmlər üç seed üzrə ortadır.

| Variant | 2023 AP-new | 2023 hadisə üzrə orta AP-new | 2023 top 1% dəqiqlik | 2023 uzaq top 1% düzgün seçim |
|---|---:|---:|---:|---:|
| Külək vektoru | 0.18052 | 0.17732 | 21.67% | 278.7 |
| Külək vektoru və yanğına görə uyğunluq | 0.18196 | 0.16948 | 21.26% | 207.0 |

Uyğunluq kanalı ümumi AP-new-i orta hesabla 0.00145 artırdı. Uzaq sahənin top 1%-ində isə üç seed üzrə −88, −103 və −24 olmaqla orta hesabla 71.7 düzgün seçim itirdi. Seed üzrə ortaları müqayisə etdikdə 23 hadisədən 11-də uzaq düzgün seçim azaldı, 11-də eyni qaldı və birində artdı. 2022-də görünən uzaq sahə qazancı 2023-də təkrarlanmadı. [Tam nəticələr](../runs/wsts_wind_replication_2023/summary.json)

## Yanğın tarixçəsinin uzaq yayılmaya təsiri

1 günlük və 5 günlük U-Net modelləri 2019 və 2021-dəki eyni 47 hadisənin 285 pəncərəsində müqayisə edilir. Model, seed, bugünkü maska, bugünkü yanğına məsafə və 340 addımlıq təlim büdcəsi eynidir. 1 günlük variantda əvvəlki dörd maskanın kanalları sıfırlanır. Əvvəlki 5 günlük checkpoint-lər nəzarət kimi istifadə olunur. Heç bir model külək və digər mühit kanalları almır. 2018 validasiya dəstində 5 pikseldən uzaq sahə üçün 10% precision hədəfində maksimum recall verən hədd seçilib 2022 və 2023-ə sabit tətbiq olunur. Test PR əyrisində eyni precision hədəfi ayrıca, təsviri qaydada ölçülür. [Təkrar işlətmə kodu](wsts_history_far.py)

| Dəst | 1 günlük uzaq AP-new | 5 günlük uzaq AP-new | 1 günlük uzaq top 1% recall | 5 günlük uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.02805 | 0.05146 | 25.80% | 34.41% |
| 2022 test | 0.00213 | 0.00425 | 7.16% | 13.60% |
| 2023 test | 0.00631 | 0.01367 | 17.66% | 27.04% |

Beş günlük tarixçə hər iki test ilində uzaq AP-new və top 1% recall-u hər üç seed üzrə artırdı. Test PR əyrisində 10% precision-u yalnız bir günlük 2023 variantının bir seed-i dörd uzaq pozitiv piksel üçün keçdi. 5 günlük variantın uzaq top 1% precision-u 2022-də 0.98%, 2023-də 1.73% oldu. [Tam nəticələr](../runs/wsts_history_far/summary.json)

### Külək vektoru ilə 1 günlük və 5 günlük tarixçə

Hər iki variant eyni günün külək vektorunun iki komponentini və külək etibarlılıq maskasını alır. Hər iki modeldə yanğına görə ayrıca külək uyğunluğu kanalı sıfırdır. Eyni pəncərələr, seed-lər və 340 addım saxlanılır. 5 günlük külək vektorlu model əvvəlki WSTS sınağından götürülür. 1 günlük modeldə yalnız əlavə dörd yanğın maskası sıfırlanır. [Təkrar işlətmə kodu](wsts_history_far.py)

| Dəst | 1 günlük uzaq AP-new | 5 günlük uzaq AP-new | 1 günlük uzaq top 1% recall | 5 günlük uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.01285 | 0.03183 | 19.46% | 29.15% |
| 2022 test | 0.00336 | 0.00392 | 12.26% | 11.99% |
| 2023 test | 0.01365 | 0.01103 | 22.72% | 21.49% |

Külək vektoru girişdə olanda 5 günlük tarixçənin uzaq top 1% üstünlüyü 2022 və 2023 dəstlərində görünmədi. 2023-də 1 günlük model hər iki uzaq göstəricidə orta hesabla öndə idi. [Tam nəticələr](../runs/wsts_history_far/wind_vector/summary.json)

### Təlim hadisələrinin küləkli modellər üçün artırılması

2019 və 2021 təlim seçimlərinə əvvəldən eyni qayda ilə seçilmiş əlavə 48 hadisə daxil edilir. Əlavə külək məlumatı eyni arxiv və eyni tarixlərdən çıxarılır. Hər iki tarixçə variantı genişləndirilmiş dəstdə sıfırdan və eyni üç seed üzrə 340 addımla öyrədilir. 47 hadisəlik variantlar nəzarət kimi qalır. 2018 validasiya və 2022–2023 test pəncərələri saxlanılır. [Təkrar işlətmə kodu](wsts_history_far.py)

| Tarixçə və təlim hadisəsi | 2022 uzaq AP-new | 2023 uzaq AP-new | 2022 uzaq top 1% recall | 2023 uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 1 gün, 47 hadisə | 0.00336 | 0.01365 | 12.26% | 22.72% |
| 1 gün, 95 hadisə | 0.00147 | 0.00777 | 6.65% | 17.27% |
| 5 gün, 47 hadisə | 0.00392 | 0.01103 | 11.99% | 21.49% |
| 5 gün, 95 hadisə | 0.00326 | 0.00984 | 14.25% | 22.95% |

Genişləndirilmiş dəstdə 95 hadisə və 566 pəncərə istifadə edildi. 5 günlük modelin uzaq top 1%-ində 2022-də orta hesabla 22, 2023-də 19 əlavə düzgün piksel tapıldı. Eyni modelin uzaq AP-new nəticəsi hər iki test ilində düşdü və testdə 10% uzaq precision hədəfinə çatılmadı. Eyni addım büdcəsi geniş dəstdə daha az epoch-a uyğun gəlir. [Tam nəticələr](../runs/wsts_history_far/wind_vector/expanded/summary.json)

### Beşgünlük küləkli modeldə 340 və 680 addım

47 və 95 hadisəlik dəstlərdə beşgünlük küləkli U-Net eyni üç seed ilə sıfırdan 680 addım öyrədilir. Bu, eyni dəst daxilində əlavə addımların təsirini və 680 addımda dəst ölçülərinin fərqini ölçməyə imkan verir. 2018 validasiya və 2022–2023 test nümunələri əvvəlki sınaqdakı kimidir. [Təkrar işlətmə kodu](wsts_history_far.py)

| Hadisə / addım | 2022 uzaq AP-new | 2023 uzaq AP-new | 2022 uzaq top 1% recall | 2023 uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 47 / 340 | 0.00392 | 0.01103 | 11.99% | 21.49% |
| 47 / 680 | 0.00402 | 0.01005 | 14.35% | 21.51% |
| 95 / 340 | 0.00326 | 0.00984 | 14.25% | 22.95% |
| 95 / 680 | 0.00429 | 0.01181 | 14.29% | 24.75% |

95 hadisəlik modeldə əlavə addımlar uzaq AP-new-i hər iki test ilində artırdı. 2023-də uzaq top 1% recall 1.80 faiz bəndi artdı. Eyni 680 addımda 95 hadisəlik variant uzaq AP-new-də hər iki ildə öndə oldu. Validasiyada seçilmiş hədlərlə həmin variantın uzaq test precision-u 2022-də 2.14%, 2023-də 4.35% idi. [47 hadisəlik nəticə](../runs/wsts_history_far/wind_vector/steps_680/summary.json) · [95 hadisəlik nəticə](../runs/wsts_history_far/wind_vector/expanded/steps_680/summary.json)

### Təlimə ayrıca 2017 ilinin əlavə edilməsi

WSTS+ arxivində 14 ardıcıl günü olan 110 hadisədən 24-ü sabit seçim seed-i ilə seçildi. Yeni hadisələr yalnız təlimə əlavə edilir. Eyni beşgünlük küləkli U-Net, 680 addım və üç model seed-i istifadə olunur. 2018 validasiya və 2022–2023 test nümunələri 95 hadisəlik nəzarətlə eynidir. Müqayisə sabit addım büdcəsində həm dəst ölçüsünün, həm də yeni müşahidə ilinin birlikdə təsirini ölçür. [Təkrar işlətmə kodu](wsts_history_far.py)

| Təlim dəsti | 2022 uzaq AP-new | 2023 uzaq AP-new | 2022 uzaq top 1% recall | 2023 uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 95 hadisə, 566 pəncərə | 0.00429 | 0.01181 | 14.29% | 24.75% |
| 114 hadisə, 680 pəncərə | 0.00243 | 0.00898 | 10.52% | 21.64% |

Seçilmiş 24 hadisənin 19-u 114 uyğun yeni pəncərə verdi. Əlavə hadisələrlə uzaq AP-new hər iki test ilində üç seed-in hamısında düşdü. Eyni 680 addım geniş dəstdə 8, əvvəlki dəstdə təxminən 10 epoch oldu. [Tam nəticələr](../runs/wsts_history_far/wind_vector/expanded/plus_2017/steps_680/summary.json)

### 566 pəncərə saxlanılmaqla 2017 nümunələrinin əvəzlənməsi

2019-dan 52 və 2021-dən 62 pəncərə sabit seed ilə çıxarıldı. Köhnə 95 hadisənin hamısından ən azı bir pəncərə saxlanıldı. Çıxarılan 114 pəncərənin yerinə 2017-dən 114 pəncərə verildi. Hər iki model 566 pəncərə ilə 680 addım öyrədildi.

| Dəst | Baza uzaq AP-new | 2017 ilə uzaq AP-new | Baza uzaq top 1% recall | 2017 ilə uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.05478 | 0.07582 | 35.24% | 34.77% |
| 2022 test | 0.00429 | 0.00339 | 14.29% | 11.10% |
| 2023 test | 0.01181 | 0.00843 | 24.75% | 19.28% |

Validadakı uzaq AP-new artımı testdə təkrarlanmadı. Hər iki test ilində üç seed-in hamısı uzaq AP-new üzrə bazadan aşağı oldu. Bu müqayisə 2017-dən seçilmiş bir nümunəyə və köhnə pəncərələrin bir əvəzlənmə seçiminə əsaslanır. [Tam nəticələr](../runs/wsts_history_far/wind_vector/expanded/replace_2017/steps_680/summary.json)

### Əvvəlki günlərdə aktiv yanğına məsafə

Nəzarət və yeni model eyni 95 hadisə, beş gündə müşahidə olunan yanğın maskaları, bugünkü yanğına məsafə, külək vektoru, üç seed və 680 addım istifadə edir. Yeni variantda əvvəlki dörd gündən hər hansı birində müşahidə edilmiş ən yaxın yanğın pikselinə məsafə ayrıca kanalda `1 / (1 + məsafə)` kimi kodlanır. Nəzarətdə həmin kanal sıfırdır. Uzaq piksellər bugünkü yanğına görə müəyyən edilir və əvvəlki dörd gündə eyni yerdə yanğın görülüb-görülməməsinə görə ayrıca qiymətləndirilir. [Təkrar işlətmə kodu](wsts_history_proximity.py)

| Dəst | Baza uzaq AP-new | Tarixi məsafə ilə uzaq AP-new | Baza uzaq top 1% recall | Tarixi məsafə ilə uzaq top 1% recall |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.05478 | 0.05488 | 35.24% | 35.53% |
| 2022 test | 0.00429 | 0.00542 | 14.29% | 15.01% |
| 2023 test | 0.01181 | 0.01285 | 24.75% | 25.93% |

Hər iki test ilində uzaq AP-new üç seed-dən ikisində artdı. 2022-də 973 uzaq pozitiv piksel müşahidəsindən 54-də, 2023-də isə 1297-dən 248-də eyni piksel əvvəlki dörd gündə aktiv olmuşdu. Əvvəlki günlərdə eyni pikseldə yanğın müşahidə edilməyən alt qrupda uzaq AP-new 2022-də 0.00316-dan 0.00372-yə yüksəldi, 2023-də isə 0.01035-dən 0.01031-ə dəyişdi. [Tam nəticələr](../runs/wsts_history_proximity/summary.json)

### 2016 ayrıca test ili

WSTS+ arxivində 14 ardıcıl günü olan 92 hadisədən 24-ü 2026 seed-i ilə seçildi. Altı saxlanmış checkpoint eyni 164 pəncərədə təkrar təlim aparılmadan qiymətləndirildi. Əsas AP-new bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən 2 467 081 piksel müşahidəsinə əsaslanır. Bu zonada 20 hadisə üzrə 10 426 pozitiv müşahidə var.

| Seed | Baza AP-new | Tarixi məsafə kanalı ilə AP-new | Fərq |
|---|---:|---:|---:|
| 42 | 0.013359 | 0.014223 | +0.000864 |
| 43 | 0.015087 | 0.017627 | +0.002540 |
| 44 | 0.015519 | 0.012460 | −0.003059 |
| Orta | 0.014655 | 0.014770 | +0.000115 |

Əsas AP-new iki seed-də artdı, birində azaldı. Bütün uzaq piksellər üzrə orta AP-new 0.013955-dən 0.013981-ə dəyişdi. Bu nümunədə orta artım kiçikdir və üç seed üzrə sabit təkrarlanmır. [Təkrar işlətmə kodu](wsts_history_proximity_holdout.py) · [Tam nəticələr](../runs/wsts_history_proximity/test_2016/summary.json)

### Uzaq və əvvəl yanğın görünməyən piksellər üçün sıralama itkisi

Hipotez budur ki, model əsas qiymətləndirmə zonasında həqiqi pozitivləri yüksək skorlu yanlış proqnozlardan ayırmağı birbaşa öyrənəndə AP-new arta bilər. Hər batch-də bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni yerdə yanğın görünməyən zonanın ən yüksək skorlu 1% neqativ logiti ortalanır. Pozitiv logit bu ortalamadan aşağı qaldıqda əlavə sıralama itkisi artır. Bu termin BCE-yə 0.1 çəki ilə əlavə edilir. Baza U-Net, 95 təlim hadisəsi, 566 pəncərə, 680 addım və üç seed müqayisədə eynidir. Əsas ölçü elə həmin zonada AP-new-dir. 2018 validasiyasında və əvvəl istifadə edilmiş 2016, 2022 və 2023 testlərində ölçülür. [Təkrar işlətmə kodu](wsts_far_ranking.py)

| Dəst | Baza AP-new | Sıralama itkisi ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.017413 | −0.031936 |
| 2016 test | 0.014655 | 0.010851 | −0.003804 |
| 2022 test | 0.003158 | 0.002371 | −0.000787 |
| 2023 test | 0.010346 | 0.006665 | −0.003681 |

Əsas AP-new validasiyada və bütün testlərdə hər üç seed üzrə azaldı. Bütün uyğun piksellər üzrə ümumi AP-new də hər dörd dəstdə üç seed-in ortasında azaldı. Müqayisə göstərilən 0.1 çəkisinə və 1% seçim qaydasına aiddir. [Tam nəticələr](../runs/wsts_far_ranking/summary.json)

### Aktiv ocaqlardan külək istiqamətində təsir kanalı

Bugünkü hər aktiv yanğın pikseli üçün külək vektoru həmin ocağın yerləşdiyi yerdən götürülür. Təsir küləyin istiqamətində daha güclüdür, məsafə ilə azalır və 36 pikseldən sonra kəsilir. Küləyin bucağı səkkiz qonşu istiqamət şablonundan ikisi arasında çəkiləndirilir. Ocaqların təsirləri toplanır və dinamik diapazonu azaltmaq üçün `log1p` tətbiq edilir. Etibarlı külək məlumatı olmayan ocaqlar kanala töhfə vermir.

Hər iki modeldə beş günlük yanğın maskaları, bugünkü yanğına məsafə və külək vektorunun ilkin kanalları saxlanılır. Yeganə giriş fərqi bazada sıfır olan kanalın yeni variantda ocaq təsiri ilə doldurulmasıdır. Hər iki model adi BCE, 95 təlim hadisəsi, 566 pəncərə, 680 addım və eyni üç seed ilə müqayisə edilir. Əsas ölçü bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən zonada AP-new-dir. [Təkrar işlətmə kodu](wsts_source_wind.py)

| Dəst | Baza AP-new | Ocaq təsiri kanalı ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.086711 | +0.037362 |
| 2016 test | 0.014655 | 0.012389 | −0.002266 |
| 2022 test | 0.003158 | 0.002513 | −0.000645 |
| 2023 test | 0.010346 | 0.007789 | −0.002557 |

Əsas AP-new 2018 validasiyasında hər üç seed üzrə artdı və əvvəl istifadə edilmiş üç test ilinin hər birində bütün seed-lər üzrə azaldı. 2023-də bütün uyğun piksellər üzrə AP-new 0.183858-dən 0.191988-ə qalxdı, uzaq alt qrupda isə azaldı. Baza əsas hədəf üçün saxlanıldı. [Tam nəticələr](../runs/wsts_source_wind/summary.json)

### Relyef və illik torpaq örtüyü

Hər hadisənin arxivdən seçilmiş ilk günlük rasterindən hündürlük, maillik, yamac istiqamətinin sinus və kosinusu, relyefin etibarlılıq maskası və MODIS LC_Type1-in 17 kateqoriyası çıxarılır. Bu sabit qatlar bazanın üç külək kanalı və beşgünlük yanğın girişləri ilə eyni 128×128 kəsikdə istifadə olunur. Yeni 22 kanal birinci konvolusiyaya sıfır çəkilərlə qoşulur. Eyni 95 təlim hadisəsi, 566 pəncərə, 680 addım, üç seed və BCE saxlanılır. Əsas metrik bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən zonada AP-new-dir. [WSTS kanal sırası](https://github.com/SebastianGer/WildfireSpreadTS/blob/main/src/dataloader/FireSpreadDataset.py) · [Təkrar işlətmə kodu](wsts_static_environment.py)

| Dəst | Baza AP-new | Relyef və örtük ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.057175 | +0.007826 |
| 2016 test | 0.014655 | 0.016975 | +0.002320 |
| 2022 test | 0.003158 | 0.002483 | −0.000674 |
| 2023 test | 0.010346 | 0.006670 | −0.003676 |

Əsas AP-new 2016-da üç seed-dən ikisində artdı, 2022 və 2023-də isə hamısında azaldı. Bütün uyğun piksellər üzrə orta test AP-new hər üç ildə yüksəldi. Bu təcrübə relyef və illik örtük kanallarının birlikdə təsirini ölçür. [Tam nəticələr](../runs/wsts_static_environment/summary.json)

### Relyefin və örtüyün ayrıca təsiri

İki variant eyni 32 kanallı giriş quruluşundan və sıfırdan başlayan əlavə kanal çəkilərindən istifadə edir. Birincidə yalnız 5 relyef kanalı, ikincidə yalnız 17 illik torpaq örtüyü kanalı aktivdir. Hər ikisində bazaya aid 10 kanal saxlanılır. Hər variant ayrıca üç seed üzrə eyni 566 pəncərə və 680 addımla öyrədilir. Əsas AP-new bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görülməyən zonada ölçülür. [Təkrar işlətmə kodu](wsts_static_environment.py)

| Dəst | Baza AP-new | Yalnız relyef | Yalnız illik örtük | Relyef və örtük birlikdə |
|---|---:|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.045388 | 0.041796 | 0.057175 |
| 2016 test | 0.014655 | 0.016023 | 0.014693 | 0.016975 |
| 2022 test | 0.003158 | 0.003044 | 0.003124 | 0.002483 |
| 2023 test | 0.010346 | 0.010521 | 0.011416 | 0.006670 |

2016-da relyef variantı üç seed-dən ikisində AP-new-i artırdı. 2023-də illik örtük variantı üç seed-in hamısında AP-new-i artırdı. 2022-də hər iki variantın orta nəticəsi bazadan cüzi aşağı idi. Hər iki ayrıca variant validasiyada orta hesabla gerilədi. [Relyef nəticələri](../runs/wsts_static_environment/terrain_only/summary.json) · [Örtük nəticələri](../runs/wsts_static_environment/land_cover_only/summary.json)

### İllik örtük modelinin qalan 2023 hadisələrində yoxlanması

WSTS+ arxivində ən azı 14 ardıcıl günü olan 68 hadisə arasından əvvəlki testə daxil edilmiş 24 hadisə ID üzrə çıxarıldı. Qalan 44 hadisənin hamısı namizəd götürüldü. Əvvəlki pəncərə qurma qaydaları tətbiq olunur. Baza və yalnız illik örtük variantının üç saxlanmış checkpoint-i eyni nümunələrdə qiymətləndirilir. Əsas metrik bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən sahədə AP-new-dir. [Təkrar işlətmə kodu](wsts_land_cover_confirmation.py)

44 hadisədən 37-si əvvəlki qaydaya uyğun 191 pəncərə verdi. Əsas zonada 2 997 507 piksel müşahidəsi və 877 pozitiv vardı.

| 2023 test dəsti | Baza AP-new | Yalnız illik örtük AP-new | Fərq |
|---|---:|---:|---:|
| Əvvəlki hadisələr | 0.010346 | 0.011416 | +0.001070 |
| Qalan hadisələr | 0.002369 | 0.001895 | −0.000475 |

Yeni hadisələrdə əsas AP-new hər üç seed üzrə azaldı. Bütün uyğun piksellər üzrə AP-new 0.178581-dən 0.191072-yə yüksəldi. Əsas hədəf üçün baza saxlanıldı. [Tam nəticələr](../runs/wsts_static_environment/land_cover_only/test_2023_confirmation/summary.json)

### Relyef modelinin eyni qalan 2023 hadisələrində yoxlanması

Yalnız relyef variantının üç saxlanmış checkpoint-i örtük sınağında istifadə olunmuş 37 hadisənin 191 pəncərəsində qiymətləndirildi. Hadisə siyahısı, əsas zonanın piksel və pozitiv sayları, eləcə də hər seed-in baza nəticəsi ilə əvvəlki örtük sınağının uyğunluğu təsdiqləndi.

| 2023 test dəsti | Baza AP-new | Yalnız relyef AP-new | Fərq |
|---|---:|---:|---:|
| Əvvəlki hadisələr | 0.010346 | 0.010521 | +0.000176 |
| Qalan hadisələr | 0.002369 | 0.001710 | −0.000659 |

Əsas AP-new hər üç seed üzrə azaldı. Bütün uyğun piksellər üzrə AP-new 0.178581-dən 0.182208-ə qalxdı. [Tam nəticələr](../runs/wsts_static_environment/terrain_only/test_2023_confirmation/summary.json)

### Gündəlik NDVI və EVI2

Proqnoz verilən günün VIIRS I1 və I2 əksolunma lentlərindən NDVI və EVI2 hesablanır. Üçüncü kanal həmin piksel üçün əksolunmanın etibarlılığını göstərir. Hər üç kanalın ilkin çəkisi sıfırdır. Variant baza ilə eyni 566 təlim pəncərəsi, 680 addım, üç seed və BCE istifadə edir. Test eyni 37 hadisə və 191 pəncərə üzərində aparılır. Əsas ölçü bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən zonada AP-new-dir. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Gündəlik NDVI və EVI2 ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.047295 | −0.002054 |
| Yeni 2023 hadisələri | 0.002369 | 0.001553 | −0.000817 |

Testdə əsas zonanın 877 pozitiv piksel müşahidəsi var və həmin zonanın 99.12%-ində əksolunma dəyərləri indekslərin hesablanma qaydasına uyğun idi. Əsas AP-new üç seed-in hamısında azaldı. Bütün uyğun test piksellərində AP-new 0.178581-dən 0.182082-yə qalxdı. [Tam nəticələr](../runs/wsts_daily_vegetation/summary.json)

### NDVI və EVI2-nin dörd günlük dəyişməsi

Hər indeks üçün proqnoz gününün dəyərindən düz dörd gün əvvəlki dəyər çıxılır. Hesablamanın hər iki gündə mümkün olduğunu bildirən maska üçüncü kanaldır. Çatışmayan cütlərdə fərq sıfır qoyulur. Müqayisədə 566 təlim pəncərəsi, 680 addım, BCE və üç seed saxlanır. Test əvvəlki 37 hadisənin 191 pəncərəsində aparılır. Əsas AP-new bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən zonada ölçülür. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Dörd günlük dəyişmə ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.040399 | −0.008950 |
| Yeni 2023 hadisələri | 0.002369 | 0.001779 | −0.000590 |

Yeni 2023 hadisələrində dəyişmə variantı əvvəlki gündəlik indeks variantından (0.001553) öndə idi və baza ilə müqayisədə hər üç seed-də gerilədi. Əsas zonanın 93.71%-ində hər iki tarix üzrə etibarlı indeks hesablandı. Bütün uyğun test pikselləri üzrə AP-new 0.178581-dən 0.181709-a qalxdı. [Tam nəticələr](../runs/wsts_vegetation_change_4d/summary.json)

### NDVI və EVI2-nin dörd ardıcıl günlük dəyişməsi

Proqnoz günü və əvvəlki dörd günün VIIRS müşahidələrindən xronoloji ardıcıllıqla dörd birgünlük fərq çıxarılır. Hər fərq NDVI, EVI2 və həmin iki gün üçün birgə etibarlılıq maskası ilə göstərilir. Bu 12 kanal sıfır ilkin çəkilərlə əlavə edilir. Birgünlük fərqi hesablamaq mümkün olmayan piksellərə sıfır verilir. Baza ilə müqayisə eyni 566 təlim pəncərəsi, 680 addım, BCE və üç seed istifadə edir. Əsas ölçü yeni 2023 hadisələrində bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən zonada AP-new-dir. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Günbəgün dəyişmə ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.047018 | −0.002331 |
| Yeni 2023 hadisələri | 0.002369 | 0.001656 | −0.000714 |

Əvvəlki 191 test pəncərəsində əsas AP-new üç seed-dən ikisində azaldı. Başlanğıc və son günü müqayisə edən variantın bu dəstdəki nəticəsi 0.001779 idi. Hədəf zonanın 83.51%-ində dörd fərqin hamısı hesablana bildi. Bütün uyğun test pikselləri üzrə AP-new 0.178581-dən 0.175363-ə düşdü. [Tam nəticələr](../runs/wsts_vegetation_daywise_change/summary.json)

### Gündəlik NDVI və EVI2 dəyərləri ardıcıl fərqlərlə birlikdə

Proqnoz günü və əvvəlki dörd gün üçün hər indeksin dəyəri və müşahidə maskası verilir. Bunlara eyni beş müşahidədən çıxarılan dörd birgünlük NDVI və EVI2 fərqi və onların cüt etibarlılıq maskaları əlavə olunur. Cəmi 27 əlavə giriş kanalının ilkin çəkisi sıfırdır. Eyni 566 təlim pəncərəsi, 680 addım, üç seed və BCE saxlanılır. Əsas AP-new yeni 2023 hadisələrinin eyni 191 pəncərəsində bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə yanğın görünməyən zonada ölçülür. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Gündəlik dəyərlər və fərqlər | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.050365 | +0.001016 |
| Yeni 2023 hadisələri | 0.002369 | 0.001620 | −0.000749 |

Yeni 2023 hadisələrində əsas AP-new bazaya qarşı hər üç seed üzrə azaldı. Yalnız günbəgün fərqlər variantının eyni testdəki orta AP-new-i 0.001656 idi. Bütün uyğun test piksellərində AP-new 0.178581-dən 0.173015-ə düşdü. [Tam nəticələr](../runs/wsts_vegetation_levels_and_changes/summary.json)

### Beş günlük NDVI və EVI2 üçün temporal attention

Hər pikseldə beş günlük NDVI və EVI2 müşahidəsi temporal attention ilə birləşdirilir. Sorğu bugünkü NDVI və EVI2, müşahidə maskası, aktiv yanğın maskası və yanğına məsafədən qurulur. Model hər gün üçün açar və dəyər hesablayır, öyrənilən gün ofsetindən istifadə edir və məlumatı çatışmayan günləri çəkilərin hesablanmasından çıxarır. Birləşmiş səkkiz xüsusiyyət və ən azı bir müşahidənin mövcudluq maskası U-Net-ə sıfır ilkin çəkilərlə qoşulur. Təlim və qiymətləndirmə əvvəlki 566 təlim pəncərəsi, 680 addım, üç seed və eyni yeni 2023 test pəncərələri ilə aparılır. Əsas AP-new bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə eyni pikseldə yanğın görünməyən sahədə ölçülür. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Temporal attention ilə AP-new | Fərq |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.058681 | +0.009331 |
| Yeni 2023 hadisələri | 0.002369 | 0.002295 | −0.000075 |

Testdə əsas AP-new seed 44-də artdı, 42 və 43-də azaldı. Temporal attention variantı həmin dəstdə əvvəlki bitki örtüyü variantlarından daha yüksək əsas AP-new əldə etdi və baza bir qədər öndə qaldı. Bütün uyğun test pikselləri üzrə AP-new 0.178581-dən 0.181080-ə yüksəldi. [Tam nəticələr](../runs/wsts_vegetation_temporal_attention/summary.json)

### Temporal attention girişində gündəlik dəyərlər və fərqlər

Beş günlük NDVI və EVI2 saxlanılır. Hər birgünlük fərq və etibarlılıq maskası sonrakı günün attention açarı və dəyərinə giriş kimi əlavə olunur. Ən köhnə günə fərq üçün sıfır verilir. Yalnız dəyərlərdən istifadə edən temporal attention variantının ilkin çəkiləri qorunur və yeni fərq girişləri sıfır çəkilərlə başlayır. Eyni 566 təlim pəncərəsi, 680 addım, BCE və üç seed saxlanır. Əsas AP-new yeni 2023 hadisələrinin eyni 191 pəncərəsində bugünkü yanğından 5 pikseldən uzaq və əvvəlki dörd gündə yanğın görünməyən sahədə ölçülür. [Təkrar işlətmə kodu](wsts_daily_vegetation.py)

| Dəst | Baza AP-new | Attention ilə dəyərlər | Attention ilə dəyərlər və fərqlər |
|---|---:|---:|---:|
| 2018 validasiya | 0.049349 | 0.058681 | 0.052330 |
| Yeni 2023 hadisələri | 0.002369 | 0.002295 | 0.001924 |

Yeni 2023 hadisələrində əsas AP-new bazaya qarşı iki seed-də azaldı və birində cüzi artdı. Yalnız dəyərləri alan attention-a nisbətən də əsas AP-new iki seed-də azaldı. Bütün uyğun test pikselləri üzrə AP-new baza ilə müqayisədə 0.178581-dən 0.180473-ə qalxdı. [Tam nəticələr](../runs/wsts_vegetation_attention_with_changes/summary.json)
