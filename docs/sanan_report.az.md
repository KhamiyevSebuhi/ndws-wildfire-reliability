# Peyk müşahidələrindən növbəti günün aktiv yanğın xəritəsinin proqnozlaşdırılması

[English](sanan_report.md) · **Azərbaycanca**

**Sənan · Team 7 · Deep Learning yekun layihəsi**

Fərdi tədqiqat hesabatı · 18 dekabr 2026 · NDWS Sanan v1

[Model və təlimat](../models/NDWS_Sanan_v1/README.az.md) · [Yekun ölçmələr](../models/NDWS_Sanan_v1/expected.json) · [Təlim əyrilərinin rəqəmləri](../models/NDWS_Sanan_v1/comparison.json) · [Eksperiment kataloqu](sanan_catalog.az.md)

## Xülasə

Sabah peykin aktiv yanğın qeydə alacağı pikselləri bu günün məlumatı ilə proqnozlaşdırdım. Əsas sualım bu idi. Model bugünkü yanğın sərhədini tanıdıqdan sonra ondan uzaqda yaranacaq aşkarlamaları da düzgün sıralaya bilirmi?

İlk U-Net bugünkü ocağın yanında yüksək skor verirdi. Halbuki NDWS validasiyasında 83 088 yeni müsbət pikselin 41 142-si ən yaxın ocaqdan beş pikseldən çox uzaqda idi. Bu səbəbdən ümumi metriklə yanaşı yeni və uzaq pikselləri də ayrıca ölçdüm. Məsafə, külək, relyef, ikiqollu encoder, attention, qraf modelləri, zaman tarixçəsi və əlavə təlim məlumatını sınadım.

Yekun NDWS versiyasında üç U-Net-in proqnozlarını ortaladım. Müqayisə üçün ayrılan 625 xəritədə ümumi AP **0.30840**, yeni piksellərdə AP **0.26402**, uzaq yeni piksellərdə AP **0.20585** oldu. İkiqollu model ümumi AP-də daha yaxşı nəticə verdi. Uzaq piksellər üçün fərq kiçik və qeyri-müəyyən qaldı. Bu nəticələr inkişaf zamanı istifadə olunmuş validasiyaya aiddir.

**Açar sözlər** · semantik seqmentasiya, U-Net, NDWS, WildfireSpreadTS, yanğın aşkarlanması, sinif balanssızlığı, etibarlılıq

## I. Tədqiqatın məqsədi və mənim töhfəm

Mənim işim modelin qurulması, öyrədilməsi, hipotezlərin sınağı və proqnoz xəritələrinin müqayisəsi idi. Komandanın NDWS formatından və ortaq metriklərindən istifadə etdim. FireComp maskalarını NDWS formatına Səbuhi uyğunlaşdırdı. Mən həmin məlumatın modelə təsirini yoxladım. Başqa komanda üzvlərinin məlumat hazırlığı və ayrıca modellərini öz nəticələrimə daxil etmirəm.

Bir xəritədə sabah alov görünən yer bu gün də aktiv ola bilər. Model bütün yüksək skorları həmin yerlərə versə, ümumi nəticəsi qənaətbəxş görünə bilər. Yeni yanğın sahəsini tapmaq üçün bu gün yanmadığı məlum olan pikselləri ayrıca qiymətləndirdim. Məsələn, əvvəlki ocaqdan uzaqda yüksək skor almış bir sahə sabah peykdə görünsə, model onu düzgün sıralayıb. Bu müşahidə alovun iki nöqtə arasındakı fiziki trayektoriyasını sübut etmir. Ayrı ocaq və ya əvvəlki müşahidənin çatışmazlığı da mümkündür.

## II. Məlumat və qiymətləndirmə

| Xüsusiyyət | NDWS | WSTS və WSTS+ sınaqları |
|---|---|---|
| Tədqiqatda rolu | Əsas komanda müqayisəsi və yekun model | Zaman tarixçəsi və uzaq aşkarlamalar |
| Müşahidə | MODIS, təxminən 1 km | VIIRS, 375 m aktiv yanğın şəbəkəsi |
| Giriş | 64 × 64, bir gün, 12 ilkin kanal | Hadisə üzrə ardıcıl günlər, bir çox sınaqda 5 gün və 128 × 128 kəsik |
| Hədəf | Sabahkı aktiv yanğın maskası | Sabahkı aktiv aşkarlama |
| 5 piksel | Təxminən 5 km | Təxminən 1.875 km |
| Əsas uzaq maska | Bu gün məlum və yanmayan, ocaqdan >5 piksel | Əlavə olaraq əvvəlki dörd gündə həmin nöqtədə aşkarlama yoxdur |

NDWS-də 14 979 təlim, 1 877 validasiya və 1 689 test nümunəsi var. Hündürlük, küləyin istiqaməti və sürəti, minimum və maksimum temperatur, xüsusi rütubət, yağıntı, quraqlıq indeksi, NDVI, əhali sıxlığı, enerji buraxma göstəricisi və bugünkü yanğın maskası girişə daxildir. Davamlı dəyişənlər üçün kəsmə sərhədləri, orta və standart kənarlaşma təlim dəstindən götürülür. Sabahın etiketi −1 olduqda pikseli itkidən və qiymətləndirmədən çıxarıram. Bugünkü maskada naməlum pikseli yeni sahəyə daxil etmirəm. [Kanal sırası](../src/constants.py) · [Hazırlıq](../src/data.py)

### A. Metriklər nəyi göstərir?

- **Precision** verilən xəbərdarlıqların hansı hissəsinin doğru olduğunu göstərir.
- **Recall** həqiqi müsbət piksellərin hansı hissəsinin tapıldığını göstərir.
- **F1** bu iki göstəricinin harmonik ortasıdır. **IoU** proqnoz və həqiqi maskanın kəsişmə sahəsini birləşmə sahəsinə bölür.
- **AP** skor həddi dəyişdikcə precision göstəricisini recall artımlarına görə çəkiləndirir. Kodda adı `auc_pr` olsa da, addımlı average precision hesablanır. AP 0.30 olması yanğınların 30%-nin tapılması demək deyil.
- **AP-new** yalnız bu gün yanmadığı məlum olan sahəyə tətbiq edilir. **Uzaq AP-new** bunun içində ən yaxın müşahidə edilən ocağa sonlu məsafəsi 5 pikseldən çox olan hissəni ölçür.
- **Top 1%** yalnız ən yüksək skorlu yüzdə bir hissəni yoxlaya bilsəydik, neçə aşkarlama əldə edəcəyimizi göstərir. Bütün yeni sahənin ilk 1%-ində uzaq aşkarlamaları saymaqla yalnız uzaq sahənin ilk 1%-ini seçmək ayrı suallardır.

### B. Nəticəni necə qorudum?

İlk laboratoriya sınaqlarında bütün 1 877 xəritədən istifadə etdim. Sonrakı mərhələdə sabit təsadüfi bölgü ilə 1 252 xəritəni epoch və hədd seçimi, 625-ni müqayisə üçün ayırdım. Eyni xəritənin pikselləri iki qrupa bölünmür. Bununla belə, yaxın tarixli xəritələr eyni hadisəyə aid ola bilər. 625 nümunəyə bir neçə dəfə baxıldığı üçün onları müstəqil test adlandırmıram.

**Keçmiş test nəticələri ayrıca saxlanılır.** Əvvəlki NDWS demo modelinin seed 42 ilə 1 689 test xəritəsində AP-si 0.362328, AP-new göstəricisi 0.274858 idi. Hazırkı üç modelli v1 üçün test bu seçimdə işlədilmədi. Keçmiş və yeni nəticələr fərqli modellərə və bölgülərə aiddir. [Əvvəlki benchmark və məqalə ilə müqayisənin sərhədləri](experiment_results.md)

## III. NDWS üzərində modelin inkişafı

### A. İtki funksiyasından başladım

Encoder təsvirin ölçüsünü azaldaraq daha geniş ərazini görür. Decoder məkan ölçüsünü bərpa edir. Eyni ölçülü qatlar arasındakı birbaşa bağlantılar kiçik ocaqların koordinatlarını qorumağa kömək edir. İlk sınaqlarda bu quruluşu sabit saxlayıb yalnız səhvlərə verilən çəkini dəyişdim.

| İlk laboratoriya sınaqları, 1 877 xəritə | AP | AP-new | F1-new |
|---|---:|---:|---:|
| Çəkili BCE | 0.3014 | 0.2512 | 0.3037 |
| Dice | 0.1944 | 0.1531 | 0.3050 |
| Focal | 0.3088 | 0.2592 | 0.3086 |

BCE-də az rast gəlinən müsbət pikselə böyük çəki verdim. Dice iki maskanın üst-üstə düşməsini birbaşa qiymətləndirir. Focal asan nümunələrin təsirini azaldır. Dice üçün bir həddə F1 qənaətbəxş olsa da, bütün skor sırası üzrə AP zəif idi. İstifadəçi xəritədə müxtəlif hədlərə baxa biləcəyi üçün Focal ilə davam etdim. Bu cədvəldə F1 həddi bütün etibarlı piksellərdən seçilmişdi. Sonrakı F1-new sınaqlarında həddi ayrıca yeni sahədə seçdim.

### B. Model bugünkü ocağın ətrafından kənara çıxa bilirmi?

| Dəyişiklik | AP-new | Nə öyrəndim |
|---|---:|---|
| Yalnız ocağa yaxınlıq | 0.0942 | Yaxınlıq faydalı başlanğıcdır, uzaq aşkarlamalara az imkan verir. |
| Standart Focal U-Net | 0.2592 | Mühit və məkan nümunələri yaxınlıqdan əlavə məlumat verir. |
| Bottleneck attention | 0.2616 | Uzaq əlaqələrə imkan vermək kiçik artım yaratdı. |
| Müxtəlif ölçülü konvolusiyalar | 0.2629 | Bir neçə radiusdan məlumat toplamaq tək radiusdan faydalı oldu. |
| 32 × 32 təsadüfi kəsik | 0.1383 | Girişin bir hissəsini çıxaranda uzaq proqnozlar zəiflədi. |
| Kəsik və üfüqi çevirmə | 0.1317 | Çevirmə itmiş məkan kontekstini bərpa etmədi. |
| Yeni sahəyə əlavə Focal itkisi | 0.2666 | Təlimi ölçmək istədiyim sahəyə yönəltmək daha faydalı oldu. |
| Spread, attention və multiscale ortası | 0.2762 | Fərqli modellərin səhvləri tam üst-üstə düşmürdü. |
| Attention-a ikiqat və üçqat çəki | 0.2748 / 0.2734 | Bir qolun təsirini artırmaq bərabər ortanı keçmədi. |

Kəsik və çevirmə birlikdə tətbiq ediləndə 5 pikseldən uzaqdakı 41 142 müsbət pikselin cəmi 17-si seçilmiş həddi keçdi. Yaxın qonşularda recall isə 0.9013 idi. Bu uyğunsuzluq ümumi F1 ilə kifayətlənməməyimin əsas səbəblərindən biri oldu. Təkcə çevirmənin zərərli olduğunu buradan çıxarmaq olmaz. Kəsiyin özü də nəticəni zəiflətmişdi.

İki encoder-i əvvəl sadə kanal birləşdirməsi və öyrənilən çəkilərlə yoxladım. Yaxın və uzaq sahələr üçün ayrıca çıxışlar, məsafəyə görə ansambl çəkiləri və uzaq müsbətlərə əlavə cəza da sınandı. İki başlıq sərhədin iki tərəfində ayrıca qərar verir. Bir başlıqda uzaq pozitivin səhvinə daha çox çəki verəndə isə eyni model hər iki sahədən öyrənir. Son versiyada ikinci yanaşmanı saxladım. [İlkin hipotezlər və qeydlər](ndws_deep_research.md)

### C. Məsafə, fiziki faktorlar və sahənin ölçüsü

Bugünkü ən yaxın ocağa Evklid məsafəsini hesablayıb **1 / (1 + d)** kanalını əlavə etdim. Ocağın özündə qiymət 1, bir piksel uzaqda 0.5-dir. Model bu sadə əlaqəni sıfırdan qurmağa daha az resurs sərf edə bilər.

| Eyni 625 xəritə, ayrı sınaqlar | AP-new | Sınağın məqsədi |
|---|---:|---|
| Məsafə bazası | 0.2501 | AP-all və AP-new eyni 4-cü epoch-u seçdi. |
| 5 × 5 və 17 × 17 sıxlıq | 0.2456 | Yaxında neçə aktiv piksel olduğunu bildirmək |
| Dörd istiqamət üzrə sektorlar | 0.2452 | Ocağın hansı tərəfdə cəmləşdiyini ayırmaq |
| Külək | 0.2486 | Ocaqla piksel arasındakı istiqaməti küləklə tutuşdurmaq |
| Yamac | 0.2281 | Yüksəklik fərqini ayrıca göstərmək |
| Köməkçi say çıxışı | 0.2577 | Ayrı-ayrı piksellərlə yanaşı ümumi yeni yanğın sahəsini öyrətmək |

Köməkçi çıxışın fikri sadədir. Bir xəritədə 2, digərində 200 yeni piksel gözlənirsə, model eyni sayda yüksək skor verməyə məcbur qalmamalıdır. Say hədəfi üçün `log1p` böyük yanğınların təsirini yumşaldır. Seed 42, 43 və 44 üzrə AP-new fərqləri +0.0076, −0.0088 və +0.0079 oldu. Bu, bir yaxşı təlimin kifayət etmədiyini göstərdi. [Nəzarətli cütlər və sürüşdürmə](ndws_experiments.md)

[Yanğın və mühit faktorları üzrə ayrıca sınaqlarda](ndws_factor_attention.md) yanğın xüsusiyyətlərindən sorğu kimi istifadə edib külək, temperatur, yağıntı, bitki və relyef siqnallarına çəki verdim. Sadə birləşdirmə, sabit proyeksiya və cross-attention variantlarını müqayisə etdim. Hündürlük xəritəsini dəyişmək, külək uyğunluğunu sıfırlamaq və işarəsini çevirmək modelin hansı girişə həssas olduğunu yoxlamağa imkan verdi. Çətin uzaq mənfi nümunələri də artırdım. Bir kanal dəyişəndə nəticənin dəyişməsi fiziki səbəb-nəticə sübutu vermir.

## IV. Tarixçə nə əlavə edir? WSTS və WSTS+

NDWS-in bir günlük maskasından əvvəlki dörd gündə həmin yerdə alov olub-olmadığını bərpa edə bilmirəm. Bu sualı hadisələr üzrə ardıcıl görüntüləri olan ayrıca dəstdə araşdırdım. Buradakı H nömrələri həmin seriyaya aiddir. WSTS H1 və NDWS H1 ayrı təcrübələrdir.

### A. Gün sayı, hadisə sayı və təlim müddəti

İlk pilotda 24 hadisə və 134 pəncərə var idi. Sonra hadisələrin sayını, bir hadisədən seçilən günlərin sayını və optimizer addımlarını ayrı-ayrılıqda dəyişdim. Ardıcıl pəncərələr eyni görüntüləri paylaşır. Bir yanğından daha çox pəncərə götürmək həmişə yeni bir yanğın görmək qədər məlumat vermir.

Bir günlük və beş günlük müqayisədə 47 hadisə, 285 pəncərə və 340 addım sabit qaldı. Bir günlük model üçün əvvəlki dörd maskanı sıfırladım. Beləcə giriş ölçüsünü eyni saxladım.

| Uzaq AP-new | 1 gün | 5 gün | Nəticə |
|---|---:|---:|---|
| 2022, külək vektoru olmadan | 0.00213 | 0.00425 | Tarixçə yaxşılaşdırdı |
| 2023, külək vektoru olmadan | 0.00631 | 0.01367 | Tarixçə yaxşılaşdırdı |
| 2022, külək vektoru ilə | 0.00336 | 0.00392 | Fərq kiçildi |
| 2023, külək vektoru ilə | 0.01365 | 0.01103 | Bir günlük variant öndə oldu |

Tarixçənin faydası digər girişlərdən asılı idi. Sonrakı nəzarətli sınaqların çoxunda 2019 və 2021-dən 95 hadisə, 566 pəncərə, hər addımda 8 nümunə və 680 yeniləmə istifadə etdim. 2017-dən 114 pəncərə əlavə etməyi, sonra köhnə nümunələrin 114-nü əvəz edib ümumi sayı sabit saxlamağı müqayisə etdim. Eyni addım sayında məlumat artdıqca hər nümunənin təkrar görülmə sayı azalır. Buna görə sonradan 668 və 798 pəncərəni, 960 addımlıq təlimi və hər nümunəyə düşən təkrar sayını ayrıca sınadım. [Hadisələr və illər](wsts_learning_curve.md) · [Təkrar sayının nəzarəti](wsts_exposure.md)

### B. Hansı girişlər uzaq sahəyə kömək edə bilər?

Əvvəlki ocaqlara məsafəni, aktiv ocaqların külək boyunca təsirini, relyefi və illik torpaq örtüyünü yoxladım. İlkin nəticəni eyni ilin başqa hadisələrində yoxlamaq vacib idi. Əlavə 2023 qrupunda ilkin 24 hadisə çıxarıldı. Qalan 44 uyğun hadisədən 37-si 191 pəncərə verdi. Əsas uzaq maskada 877 müsbət piksel müşahidəsi var idi. Burada beşgünlük baza 0.002369, sadə məsafə qaydası 0.002956 AP aldı. Bu, sadə müqayisə modelini niyə saxlamaq lazım olduğunu göstərir.

NDVI və EVI2 üçün səviyyə, ilk və son günün fərqi, ardıcıl günlərin fərqləri, səviyyə ilə fərqlərin birləşməsi və iki temporal attention variantını sınadım. Günlük faylda indeksin olması onun hər gün yenidən ölçülməsi demək deyil. Ardıcıl sıfır fərqlər bitki örtüyündə dəyişiklik olmadığına tam sübut vermir. [Bitki örtüyü və zaman sınaqları](wsts_learning_curve.md)

### C. Decoder, pooling və qraf

[Decoder sınaqlarında](decoder_attention_experiments.md) son çıxışdan əvvəl məkan və kanal çəkilərini, onların ardıcıl birləşməsini, yüksək ayırdetməli skip gate-i, lokal sorğu-açar-dəyər əlaqələrini və proyeksiya başlıqlarını müqayisə etdim. 1 × 1 konvolusiya hər pikselin çoxsaylı xüsusiyyətlərini bir skora çevirir. Attention həmin xüsusiyyətlərə çəki verir. Buna görə əksər sınaqlarda son proyeksiyanı saxladım. Ümumi AP-new üçün ilkin model üstün qaldı.

[Pooling müqayisəsində](pooling_experiments.md) maksimum, orta və öyrənilən çəkilərlə kiçiltməni həm encoder, həm də zaman maskasında yoxladım. İki orta pooling uzaq zonada orta hesabla 29 əlavə düzgün seçim verdi, amma ümumi AP-new 0.00118 azaldı. Kiçik ocaqları qorumaq və geniş ərazini ümumiləşdirmək arasında seçim yaranır.

Bir ocağın uzaq pikselə təsirini hesablamaq üçün qraf qurdum. Hər aktiv 8 × 8 sahə mənbə rolunu oynayır. Hədəf öz xüsusiyyətlərini mənbənin xüsusiyyətləri və aralarındakı məsafə ilə birlikdə işləyir. Öyrənilən qapı alınan məlumatın nə qədərini istifadə etməyə qərar verir. Ən yaxın dörd qonşu eyni ocağa aid ola bilər. **BandGraph** bu problemi azaltmaq üçün mənbələri 5 pikselə qədər, 5–15 və 15-dən uzaq qruplardan ayrıca seçir.

İlk seriyada xəritə üzrə risk düzəlişi, sayın məkan üzrə paylanması, kəsikdən əvvəl tam xəritədə məsafə, aşkarlama saatı, ConvGRU, aktiv ocaq qrafı və hərəkət sahəsi modellərini müqayisə etdim. ConvGRU bütün yoxlanmış qruplarda uzaq AP-new və top 1% recall-u azaltdı. Qraf bəzi sınaqlarda uzaq düzgün seçimləri artırdı. Aşkarlama saatı ilə dörd mənbəli qrafın birləşməsini WSTS V1 adlandırdım. Bu ad yekun **NDWS Sanan v1** paketindən ayrıdır. [Qrafın quruluşu](wsts_fire_graph.md) · [Saat və qraf](wsts_hour_graph.md) · [Təkrar sınaq](wsts_v1_replication.md)

### D. Sabitlik və özünənəzarətli öyrənmə

- **Mənbə seçimi.** Sabit və dəyişən qonşu sayı, yumşaq və diskret seçim, zaman üzrə mənbə izi, külək çəkisi, öyrənilən məsafə sərhədləri və aktivliyin artımına görə sıralama sınandı. Ən yaxşı validasiya sərhədləri başqa illərdə sabit sərhədləri ardıcıl keçmədi.
- **Təlim və çevirmələr.** Dropout, kosinus üzrə azalan öyrənmə sürəti, fərqli dayandırma qaydaları və altı seed üzrə orta skorları yoxladım. Üfüqi çevirmədə günlər eyni qayda ilə çevrildi, küləyin üfüqi komponentinin işarəsi dəyişdirildi. İlk sınaqda uzaq düzgün seçimlərdəki 31 piksellik artım əlavə seed-lərdə 3-ə düşdü.
- **Gizlədilmiş günü bərpa etmək.** SSL mərhələsində girişdən bir günü gizlədərək modeli tarixçədən öyrənməyə yönəltdim. Sonra əsas proqnoz tapşırığına keçdim. Əlavə təlim addımlarının təsirini ayırmaq üçün ümumi büdcəsi uyğun nəzarət və genişləndirilmiş məlumat variantları qurdum. 15 pikseldən uzaqdakı artım 45–47 seed-lərində təkrarlanmadı.
- **Əlavə hədəflər.** Sayı daha düzgün hesablamaq, pikseli düzgün yerləşdirməyi təmin etmir. Qrafda say xətası azalsa da, sıralama üzrə sabit artım alınmadı. Kənar ocaqlar, tam məsafə və yaxın-uzaq modellərin qarışığı üçün də ayrıca nəzarətlər saxladım.

[Sabitlik qeydləri](wsts_experiment_ledger.md) · [SSL təkrarı](wsts_ssl_replicate.md) · [Qrafın dörd variasiyası](wsts_band_trials.md)

## V. WSTS üzrə ikinci hipotez seriyası

Burada baza sabit məsafə qrupları olan qrafdır. Bir çox sınaqda 42–44 və 45–47 seed-lərini iki ayrı üçlü kimi müqayisə etdim. Eyni hadisənin örtüşən pəncərələri hadisə üzrə bölgülərdə bir yerdə saxlanıldı. Bir sıra təlimlərdə 2018 validasiyasında minimum çəkili BCE-dən ən çox 5% uzaq olan checkpoint-lər arasında yüksək AP seçildi. Yalnız AP ilə seçimi də yoxladım.

| Sınaq | Nəyi dəyişdim və nə öyrəndim |
|---|---|
| [H1](wsts_h1_history.md), [H2](wsts_h2.md), [H3](wsts_h3.md) | Keçmiş ocaqlara yaxınlıq, əvvəlki günlərin qrafı və yaşa görə qapı. Günləri qarışdırmaqla tarix sırasının təsirini yoxladım. Yaş məlumatı H2 üzərində təkrarlanan üstünlük vermədi. |
| [H4](wsts_h4.md), [H5](wsts_h5.md), [H6](wsts_h6.md) | Qraf düzəlişinə qapı qoydum, son çəkiləri ortaladım və hadisələri bərabər və qarışıq ehtimalla seçdim. Bir validasiya ilində artım hadisə üzrə bölgülərə sabit keçmədi. |
| [H7](wsts_h7.md) | Təsadüfi aktiv pikselləri, 32 × 32 bloku və ya əvvəlki bir günü gizlətdim. Blok təlimi əlavə 2023-də təmiz AP-ni nisbi 28.5% artırdı. İlkin 2023 hadisələrində nəticə zəiflədi. Süni boşluqlar real buludların tam modeli deyil. |
| [H8](wsts_h8.md), [H9](wsts_h9.md) | Kiçik sürüşmə, kiçiltmədən əvvəl yumşaltma və seçilmiş 5% piksel üçün əlavə düzəliş. BlurPool skor dəyişməsini 38.9% azaltdı. Bu, bütün bölgülərdə daha yüksək AP vermədi. |
| [H10](wsts_h10.md), [H11](wsts_h11.md) | Müsbət pikselin mənfidən yuxarı sıralanmasını öyrədən cüt itki, BCE ilə hibrid və Smooth AP. Hibrid üçün 0.05, 0.10, 0.25 və 0.50 çəkilərində qalib bölgüdən asılı idi. |
| [H12](wsts_h12.md) | Uzaq müsbət pikseli eyni məsafə qrupunun mənfiləri ilə müqayisə etdim. Əlavə 2023-də arxiv bazasına görə nisbi 65.6% artım oldu. Başlanğıc AP kiçik olduğundan nisbi artım böyük görünür. |
| [H12.1–H12.4](wsts_h12_sweep.md) | Ayrılıqda dropout 0.25, weight decay 0.001, sıralama çəkisi 0.10 və qlobal/lokal 0.125 + 0.125 bölgüsü. H12.2 birləşdirilmiş hadisə müqayisəsində güclü idi. Əlavə 2023-də dördü də H12-dən geri qaldı. |
| [H13.1–H13.3](wsts_h13.md) | Hibrid, H12 və H12.2 modellərinə eyni blok gizlətməsini əlavə etdim. H13.3 öz valideyninə görə əlavə 2023-də təmiz AP-ni nisbi 22.8%, boşluqlu AP-ni 32.1% artırdı. |
| [H14.1–H14.4](wsts_h14.md) | Hibrid, H12, H13.2 və H13.3-ə BlurPool əlavə etdim. Hər birini yumşaltmasız variantı ilə eyni təmiz və sürüşdürülmüş piksellərdə yoxladım. Cüt fərqlərin intervalları sıfırı əhatə etdi. |

### A. Əvvəl istifadə olunmamış hadisələr və ansambllar

2020-ci il üzrə əvvəlki sınaqlarda istifadə etmədiyim 106 hadisəni ayırdım. 105 hadisə 626 pəncərə verdi. Arxiv bazası 0.029912, H14.1 isə 0.031427 əsas AP-new aldı. H13.3 və H14.4 də həmin müqayisəyə daxil idi. Üç fərqin də 95% intervalına sıfır daxil idi. H14.1-in AP artımına baxmayaraq, 15 pikseldən uzaqdakı düzgün seçimlər azaldı.

E1 və E2-də H14.1-i H13.3 və H14.4 ilə ayrı-ayrı, E3-də üçünü birlikdə, E4-də məsafəyə görə müxtəlif çəkilərlə birləşdirdim. Çəkiləri inkişaf illərində seçdim. 2018-i çıxaranda dörd seçim də dəyişdi. E4 ansambllar arasında öndə olsa da, H14.1-i keçmədi. Bu mərhələdə həmin 2020 hadisələrinin əvvəlki nəticələri artıq məlum idi. [İlkin yoxlama](wsts_independent_2020.md) · [Dörd ansambl](wsts_ensemble_dev.md)

### B. Müşahidə keyfiyyəti və çoxhədəfli öyrənmə

Peykin yanğın aşkarlamaması ərazinin tam müşahidə edildiyini göstərmir. Reflektans kanallarından beş mövcudluq göstəricisi çıxardım. Bu məlumat real müşahidə keyfiyyətini yalnız qismən təsvir edir. Sonra bu gün aktiv yerlərin sabah yenidən görünməsini ikinci tapşırıq kimi verdim. Shared variantı eyni çıxışdan, Dual isə ayrıca çıxışdan istifadə edir.

[Shared təkrarı](wsts_shared_results.md) ilə yanaşı [M1](wsts_m1_results.md) seriyasında köməkçi itkinin 0.05 çəkisini 0.01 və 0.025 ilə müqayisə etdim. [M2.1–M2.4](wsts_m2_results.md) üçün dropout 0.20, 0.25, 0.30 və zəif köməkçi itki ilə 0.25 oldu. [M3.1–M3.4](wsts_m3_results.md) üçün AdamW weight decay 0.0005, 0.001, 0.005 və zəif köməkçi itki ilə 0.001 oldu.

M3.4 əlavə 2023-də əsas AP-new üzrə 0.003628, arxiv bazası 0.002683 aldı. Lakin hadisə üzrə üç bölgünün orta AP-new nəticəsi M3.4-də 0.043860, bazada 0.047383 idi. Bir ilin müsbət nəticəsi ilə arxitekturanı yekun model elan etmədim. [Etiket auditi](wsts_data_review_dec17.md) · [Müşahidə göstəriciləri](wsts_obs_results.md) · [Shared və Dual](wsts_mtl_repeat.md)

## VI. NDWS-ə qayıdış və əlavə məlumatın təsiri

### A. FireComp sınağı

14 979 NDWS nümunəsinə 17 973 FireComp nümunəsi əlavə edib 32 952 təlim nümunəsi aldım. Validasiya dəyişmədi. Əlavə nümunələrdə bugünkü və sabahkı maskalar var, amma 11 mühit kanalının yerinə neytral dəyərlər yazılıb. Deməli, nümunələrin təxminən 54.5%-i üçün külək və relyef haqqında yeni ölçmə daxil olmur. Məlumat auditində 42 təkrar FireComp maska cütü tapıldı. NDWS validasiyası ilə eyni FireComp maska cütü tapılmadı. Maska müqayisəsi hadisələrin tam müstəqilliyini sübut etmir.

| Seed 42, eyni 625 xəritə | AP-new | Uzaq AP-new |
|---|---:|---:|
| Yalnız NDWS | 0.25767 | 0.19890 |
| NDWS + FireComp | 0.25680 | 0.19726 |
| NDWS, əlavə 3 epoch NDWS | 0.25815 | 0.19861 |
| Qarışıq, əlavə 3 epoch NDWS | 0.25726 | 0.20051 |
| Qarışıq, əlavə 3 epoch qarışıq | 0.25900 | 0.19967 |
| Qarışıq, eyni əlavə təlim və BandGraph | 0.25905 | 0.19983 |

Əvvəlki qrafı NDWS-ə uyğunlaşdıranda yalnız bugünkü aktiv ocaqlardan əlaqə qurdum. Yeni qolun son proyeksiyasını sıfırdan başladaraq ilkin proqnozu qorudum. Qrafsız davam təlimi ilə müqayisədə uzaq AP fərqi +0.00016 oldu. 95% interval [−0.00009, +0.00045] təşkil etdi. Burada sadəcə əlavə addımların gətirdiyi artımı qrafın uğuru kimi yazmaq düzgün olmazdı. [Məlumat auditi](../runs/ndws_32952_audit/report.md) · [Qraf nəzarəti](../runs/ndws_32952_audit/graph_compare.md)

### B. NDWS H1 və H1.1

İkiqollu modeldə yanğın maskası ilə yaxınlıq kanalını bir encoder-ə, 11 mühit kanalını digərinə verdim. Hər miqyasda öyrənilən məkan çəkisi bir qolun təsirini artıranda digərinin təsirini azaldır. İlkin çəkilər bərabərdir. Məqsəd eyni külək şəraitinin aktiv ocağın mövqeyindən asılı olaraq fərqli təsir göstərməsinə imkan vermək idi.

Seed 42-də H1 yalnız NDWS ilə 0.26468 AP-new və 0.20965 uzaq AP-new, qarışıq məlumatla 0.25225 və 0.18032 aldı. Qarışıq H1-in uzaq fərqi −0.02932, 95% intervalı [−0.04396, −0.01578] oldu. Növbəti mərhələdə yalnız NDWS saxladım. Bu sınaq FireComp-un bütün istifadə üsullarını istisna etmir. Neytral kanalları və mənbələr arasındakı başqa fərqləri ayrılıqda ölçməmişəm.

| Seed | Baza uzaq AP-new | H1 uzaq AP-new | H1 − baza |
|---|---:|---:|---:|
| 42, ilkin | 0.19890 | 0.20965 | +0.01074 |
| 43 | 0.18040 | 0.21458 | +0.03419 |
| 44 | 0.20701 | 0.16431 | −0.04270 |
| 45 | 0.19469 | 0.19621 | +0.00152 |
| Yalnız əlavə üç seed-in ortası | 0.19403 | 0.19170 | −0.00233 |

Seed başlanğıc çəkilərini və nümunələrin sırasını təyin edən ədəddir. Eyni üsulun müxtəlif başlanğıclarda nə qədər dəyişdiyini görmək üçün onu dəyişdim. Əlavə üç seed üzrə fərqin 95% intervalı [−0.01265, +0.00931] oldu. Seed 44-dəki itki digər iki artımı üstələdi. [H1 müqayisəsi](../runs/ndws_32952_audit/h1_compare.md) · [H1.1 bütün cütlər](../runs/ndws_32952_audit/h11_ndws/comparison.md)

### C. H1.2 və yekun seçim

Hər iki modelin ən dərin skip bağlantısında və bottleneck çıxışında təlim vaxtı təsadüfi xüsusiyyət xəritələrinin 15%-ni söndürdüm. Məqsəd modelin bir neçə güclü kanaldan həddən çox asılılığını azaltmaq idi. Hər model üçün 43, 44 və 45 ilə altı yeni təlim apardım. Əvvəlki Dropout-suz gedişlərdə də seçilmiş epoch-un ilk 10 epoch üzrə ən yaxşı olduğunu yoxladım.

Hər seed-də seçim AP-new üzrə ən yaxşı çəkiləri götürdüm. Sonra üç modelin eyni pikseldəki skorlarını ortalayıb AP-ni yenidən hesabladım. Əvvəlki cədvəldə isə üç ayrı AP-nin ortası göstərilir. AP piksel sırasından asılıdır, buna görə bu iki hesablama eyni rəqəmi vermir.

**Əvvəlcədən müəyyən edilmiş qayda.** 1 252 xəritədə AP-new baza ansamblından aşağı düşməməli idi. Bu şərti ödəyənlər arasında uzaq AP-new üstün tutuldu. Sağdakı üç sütun seçimin ardınca hesablandı.

| Üç modelli variant | Seçim AP-new | Seçim uzaq | 625 AP | 625 AP-new | 625 uzaq |
|---|---:|---:|---:|---:|---:|
| **Baza** | **0.28552** | **0.23016** | 0.30840 | 0.26402 | **0.20585** |
| H1 | 0.28505 | 0.21765 | **0.31499** | **0.26884** | 0.20459 |
| Baza + Dropout | 0.28494 | 0.22703 | 0.30818 | 0.26108 | 0.20261 |
| H1 + Dropout | 0.28095 | 0.21677 | 0.29935 | 0.25579 | 0.19425 |

H1-in ümumi AP üstünlüyünü nəzərə aldım. Bununla belə, 625 xəritəyə baxdıqdan sonra seçim qaydasını dəyişmədim. H1 ilə baza arasında uzaq fərqin intervalı [−0.01202, +0.01048] oldu. Baza bütün şəraitdə üstün elan edilə bilməz. Hazırkı məqsəd üçün daha sadə variantı saxladım.

## VII. NDWS Sanan v1-in quruluşu

~~~mermaid
flowchart TD
    X["12 NDWS kanalı və yaxınlıq xəritəsi"] --> A["64 × 64 · 32 kanal"]
    A --> B["32 × 32 · 64 kanal"]
    B --> C["16 × 16 · 128 kanal"]
    C --> D["8 × 8 · 256 kanal"]
    D --> E["4 × 4 · 512 kanal"]
    E --> F["8 × 8 · 256 kanal"]
    F --> G["16 × 16 · 128 kanal"]
    G --> H["32 × 32 · 64 kanal"]
    H --> I["64 × 64 · 32 kanal"]
    D -. skip .-> F
    C -. skip .-> G
    B -. skip .-> H
    A -. skip .-> I
    E --> J["Məkan üzrə orta və xətti qat · təlimdə say hədəfi"]
    I --> K["1 × 1 konvolusiya və sigmoid"]
    K --> L["Üç seed-in skor ortası · 64 × 64"]
~~~

Hər əsas blokda iki 3 × 3 konvolusiya, BatchNorm və ReLU istifadə olunur. Encoder-də MaxPool ölçünü yarıya endirir. Decoder transpoz konvolusiya ilə böyüdür, uyğun encoder xəritəsini əlavə edir və məlumatı iki konvolusiya ilə birləşdirir. Son qat hər pikselə bir logit verir. Sigmoid bunu 0–1 arası skora çevirir. Bu skor ayrıca kalibrasiya olunmayıb. Məsələn, 0.8 qiymətini avtomatik 80% real yanğın ehtimalı kimi şərh etmirəm.

### A. Təlim resepti

AdamW, öyrənmə sürəti 0.001, weight decay 0.0001, batch 16 və tam 64 × 64 xəritələr istifadə etdim. Focal itkisinin γ parametri 2-dir. Uzaq yeni müsbət pikselin itki çəkisi ikiqatdır. Etibarlı piksellərin hamısı üzrə orta itki ilə yeni sahədəki orta itkiyə bərabər çəki verdim. Yeni sahə boşdursa yalnız ümumi itki qalır.

$$
L = 0.5 L_{all} + 0.5 L_{new} + 0.002 L_{count}.
$$

Say hissəsi yeni müsbət piksellərin sayının loqarifmi ilə köməkçi çıxış arasındakı Smooth L1 itkisidir. Say çıxışı proqnoz mərhələsində lazım olmur. [Şəbəkə](../models/NDWS_Sanan_v1/src/models/unet.py) · [İtki və təlim](../models/NDWS_Sanan_v1/src/train.py) · [Yekun çəkilərin siyahısı](../models/NDWS_Sanan_v1/manifest.json)

### B. Overfitting yoxlaması

| Seed | Seçilən epoch | Train loss, seçilən → 10 | Val loss, seçilən → 10 | Seçim AP-new, seçilən → 10 |
|---|---:|---|---|---|
| 43 | 5 | 0.01181 → 0.01057 | 0.01881 → 0.01977 | 0.27290 → 0.27050 |
| 44 | 7 | 0.01132 → 0.01063 | 0.01745 → 0.01875 | 0.27559 → 0.25819 |
| 45 | 3 | 0.01225 → 0.01064 | 0.01753 → 0.01870 | 0.27345 → 0.26129 |

Hər üç halda təlim xətası azalarkən validasiya xətası artdı. Train loss say hədəfini də ehtiva edir, validation loss isə yalnız seqmentasiyanı ölçür. Ona görə iki sütunun bir-birindən nə qədər böyük olmasına yox, hər birinin zamanla necə dəyişməsinə baxdım. Son epoch əvəzinə əvvəlki çəkiləri saxlamaq gec mərhələdəki zəifləmənin təsirini məhdudlaşdırır. Ansambl da fərqli başlanğıcların təsirini yumşaldır. Overfitting riski qalır. [12 təlimin müqayisəsi və intervallar](../models/NDWS_Sanan_v1/comparison.az.md)

## VIII. Xəbərdarlıq həddi və praktik məhdudiyyət

Hər sahədə F1-i maksimum edən həddi 1 252 xəritədə seçib 625 xəritədə dəyişmədən tətbiq etdim. Bunlar ayrı qiymətləndirmə rejimləridir.

| Sahə | Hədd | Precision | Recall | F1 | IoU | Düzgün | Yanlış xəbərdarlıq | Qaçırılan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bütün məlum piksellər | 0.37428 | 30.51% | 44.58% | 0.3623 | 0.2212 | 16 292 | 37 113 | 20 250 |
| Yeni | 0.35693 | 27.61% | 38.77% | 0.3225 | 0.1922 | 11 438 | 29 994 | 18 066 |
| Uzaq yeni | 0.35697 | 31.96% | 27.28% | 0.2944 | 0.1726 | 3 931 | 8 367 | 10 480 |

**70% aşkarlama hədəfi nə qədər baha başa gəlir?** Seçim dəstində azı 70% recall verən ən yüksək həddi ayrıca tapdım. Yeni sahədə hədd 0.24272-yə düşdü. Digər 625 xəritədə 29 504 müsbət pikselin 20 401-i tapıldı. Recall 69.15%-ə çatdı, precision isə 14.25%-ə endi. F1 rejimi ilə müqayisədə əlavə 8 963 düzgün piksel üçün 92 723 əlavə yanlış xəbərdarlıq yarandı. Uzaq sahənin ayrıca rejimində recall 66.59%, precision 5.68% oldu. [V1 hədləri və saylar](sanan_recall70.json)

Əgər yalnız ən yüksək 1% yeni pikselə baxmaq mümkündürsə, 24 431 seçimin 8 168-i doğrudur. Bu, 33.43% precision və 27.68% recall deməkdir. Bu nəticələr xəritəni araşdırma üçün prioritet siyahısı kimi qiymətləndirməyə imkan verir. Avtomatik əməliyyat xəbərdarlığı üçün etibarlılıq sübutu yoxdur.

## IX. Nəticə və təkrar yoxlama

Əsas dərsim ölçmə sahəsinin model seçimini dəyişməsidir. Ümumi AP, uzaq AP və sabit büdcədə tapılan piksel sayı eyni modeli seçməyə bilər. İkinci dərsim daha çox təlim məlumatının faydasını onun kanallarından və etiketindən ayrı qiymətləndirməyin çətinliyidir. Sınaqlarımda NDWS ilə birbaşa uyğun məlumat və üç fərqli başlanğıc hazırkı versiya üçün daha əsaslandırılmış seçim oldu.

Növbəti mərhələdə həddi və çəkiləri dəyişmədən hadisə və il üzrə yeni bölgüdə yoxlama aparmaq, xüsusilə yanlış pozitivləri bulud, relyef və ocağa məsafə üzrə araşdırmaq istərdim. Əvvəllər baxılmış test nəticələri olduğu üçün yeni bölgü daha güclü sübut verərdi.

[Yaqub üçün təlimat](../models/NDWS_Sanan_v1/README.az.md) saxlanmış skorlarla və birbaşa çəkilərdən yoxlamanı ayırır. Model paketinin yerli sınağında 1 877 xəritə üzrə yenidən hesablanan və saxlanmış skorların maksimum mütləq fərqi 0 oldu. Başqa GPU və hesablama dəqiqliyi ilə kiçik fərqlər mümkündür. Əlavə araşdırmalar üçün [sınaq kataloqu](sanan_catalog.az.md) və [mənbə kodu](../src) təqdim olunur.

## İstinadlar

1. Huot və b., [Next Day Wildfire Spread](https://arxiv.org/abs/2112.02447). NDWS məlumatının quruluşu və ilkin benchmark.
2. [WildfireSpreadTS, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html). Hadisələr üzrə çoxgünlük müşahidələr və [məlumat arxivi](https://zenodo.org/records/8006177).
3. Ronneberger, Fischer və Brox, [U-Net](https://arxiv.org/abs/1505.04597). Encoder, decoder və birbaşa bağlantılar.
4. Lin və b., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002). Asan nümunələrin itkiyə təsirinin azaldılması.
5. [FireComp məlumat səhifəsi](https://huggingface.co/datasets/justuskarlsson/FireComp). Layihədə komandanın uyğunlaşdırdığı maskalar istifadə edilib.
