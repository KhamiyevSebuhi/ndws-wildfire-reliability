# WSTS üzrə beş istiqamət və etiket auditi

17 dekabr 2026 · Mövcud proqnozların təkrar təhlili · Yeni model öyrədilməyib

**Qərar.** Baza müqayisə modeli olaraq qalır. H14.1 əsas namizəddir. Əvvəlcə hadisələr üzrə model seçimini sabitləşdirək və müşahidə keyfiyyətini yoxlayaq. Paralel hazırlana bilən ilk arxitektura sınağı təkrar aşkarlama üçün ikinci çıxışdır. [Dörd arxitektura üzrə fərziyyələr, nəzarətlər və mənbələr](wsts_methods_dec17.md).

## 1. Data və etiket keyfiyyəti

### Nəyi proqnozlaşdırırıq?

[WildfireSpreadTS](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf) gündəlik aktiv yanğın aşkarlamalarını 375 metrlik şəbəkədə təqdim edir. Bizim sualımız sabah aşkarlanacaq piksellərin sıralanmasıdır. [Əsas maska](../src/wsts_ranking.py) bu gün kəsik daxilində ən yaxın aktiv pikseldən 5 pikseldən çox uzaqda olan və əvvəlki dörd gündə eyni koordinatda aşkarlama olmayan nöqtələri saxlayır. Başqa ocaq, gec müşahidə və həqiqi yayılma bu tərifə uyğun gələ bilər. Heç biri təkcə bu etiketlə sübut olunmur. Məqalənin bütün yanğın pikselləri üzrə nəticəsini bu AP ilə müqayisə etməyək.

[2020 oxuyucusu](wsts_independent_fetch.py) 23-cü kanalda sonlu və müsbət dəyəri aktiv sayır. Qalan dəyərlər eyni False koduna düşür. Bu fayllardan buludlu və ya müşahidəsiz pikselin payını hesablamaq mümkün deyil. HHMM=0 halının mənasını ilkin mənbə ilə tutuşdurmaq lazımdır. İlk dörd və son günün saatları keşdə qəsdən sıfırlanıb. Onları müşahidə boşluğu saymaq olmaz. [Külək kodu](wsts_wind_transfer.py) hər iki triqonometrik komponenti və etibarlılıq bayrağını saxlayır. [Müəlliflərin bucaq barədə xəbərdarlığı](https://github.com/SebastianGer/WildfireSpreadTS) bizim kodda həmin xəta olduğunu göstərmir.

[2020 auditi](wsts_label_sensitivity.py) 106 hadisənin 14 günlük tarix ardıcıllığını və giriş günlərinin saat maskasını yoxladı. 105 hadisənin 626 pəncərəsində 128×128 kəsik, hadisə ID-si, etiket, əsas və >15 maskaları yenidən quruldu və keşlə tam uyğun gəldi. Bu, keşin daxili uyğunluğunu yoxlayır. Mənbə rastrının coğrafi dəqiqliyi və faktiki yanğın ayrıca yoxlanmalıdır. [14 günlük interval](wsts_archive.py) hadisə arxivinin ortasından seçilir. Bu seçim hadisənin tam uzunluğunu tələb edir. Real vaxt simulyasiyasında ilk əlçatan ardıcıl tarixlərdən irəli hərəkət edən pəncərələr də qiymətləndirilməlidir.

### Müsbət piksellər neçə hadisədən gəlir?

[Hesablama](wsts_cohort_labels.py) saxlanmış maskalarda dəstlər arasında eyni hadisə ID-si tapmadı. Fərqli identifikatorlar coğrafi ayrılığa zəmanət vermir. Saylar piksel-gün müşahidələridir. Boş pəncərə əsas maskada müsbət nümunəsi olmayan pəncərədir.

| Dəst | Hadisə / müsbət hadisə | Pəncərə / boş | Müsbət | Müsbət payı | Ən iri 5 hadisənin payı |
|---|---:|---:|---:|---:|---:|
| Təlim 2019 və 2021 | 95 / 73 | 566 / 347 | 10 124 | 0,1162% | 46,79% |
| Seçim 2018 | 12 / 11 | 65 / 38 | 833 | 0,0834% | 94,72% |
| 2016 | 24 / 20 | 164 / 74 | 10 426 | 0,4226% | 58,43% |
| 2020 | 105 / 85 | 626 / 363 | 19 314 | 0,2029% | 48,37% |
| 2022 | 20 / 11 | 84 / 53 | 919 | 0,0682% | 80,41% |
| 2023 ilkin | 23 / 16 | 133 / 73 | 1 049 | 0,0520% | 66,16% |
| 2023 əlavə | 37 / 21 | 191 / 131 | 877 | 0,0293% | 66,48% |

2016 və əlavə 2023 arasında müsbət payı 14,4 dəfə dəyişir. Fərqli illərin xam AP-si hadisə seçimi və sinif tezliyi ilə dəyişə bilər. Eyni maskada modellərin cüt fərqini, müsbət payını, hadisə üzrə orta AP-ni və boş pəncərələrə düşən xəbərdarlıqları birlikdə verək. Boş pəncərələri silməyək.

### Model seçimi bir hadisəyə nə qədər həssasdır?

2018-də iki üç-seed qrupunun AP ortası bazada 0,069499, H14.1-də 0,046071-dir. Hər dəfə bir hadisəni qiymətləndirmədən çıxaranda 12 haldan birində sıra çevrilir. 217 müsbət pikseli olan 2018_fire_21804577 çıxanda baza 0,007488, H14.1 isə 0,010345 alır. Ən çox müsbəti olan digər hadisə çıxanda baza üstünlüyü artır. Bu həssaslıq sınağında çəkilər və checkpoint sabitdir. Hadisəni silməyə və ya checkpoint-in dəyişəcəyini iddia etməyə əsas yoxdur.

### Uzaq proqnozun zəifliyini kəsik və tarixçə izah edirmi?

Hər qrupda əvvəl 42–44 və ya 45–47 seed-lərinin skorları ortalanır, sonra iki AP-nin ortası götürülür. Eyni dondurulmuş proqnozlar saxlanılır. Tam grid şərti yalnız qiymətləndirmə maskasını daraldır.

| 2020 maskası | Müsbət | Baza | H14.1 | H13.3 | H14.4 |
|---|---:|---:|---:|---:|---:|
| Əsas | 19 314 | 0,029912 | 0,031427 | 0,028351 | 0,028278 |
| Tam griddə də >5 | 19 292 | 0,029914 | 0,031433 | 0,028349 | 0,028281 |
| 5 < d ≤ 15 | 11 196 | 0,048143 | 0,049609 | 0,047844 | 0,047584 |
| d > 15 | 8 118 | 0,003576 | 0,003492 | 0,002639 | 0,002845 |
| Tam griddə də >5 və tarixçədə 1 piksel daxilində aşkarlama yoxdur | 18 763 | 0,030129 | 0,031703 | 0,029015 | 0,029037 |
| Tam griddə də >15 və eyni tarixçə şərti | 7 928 | 0,003424 | 0,003307 | 0,002406 | 0,002639 |

Əsas müsbətlərin 539-u əvvəlki dörd gündə köhnə ocaqdan ən çox bir piksel uzaqdadır. Evklid məsafəsi diaqonal qonşunu daxil etmir. Tam grid yalnız 22 müsbəti >5 qrupundan çıxarır. Bu iki dəyişiklik çox uzaqda sıralamanı düzəltmədi. >15 qrupunda müsbət payı 0,0963%, orta məsafədə 1,0283%-dir. AP fərqini bütünlüklə modelə aid etmək olmaz. Ən iri beş hadisəsiz baza və H14.1 müvafiq olaraq 0,038100 və 0,039664, on hadisəsiz 0,032004 və 0,032858 alır. Bunlar sonradan aparılan diaqnostikalardır.

t+2 günü mövcud olan 18 868 müsbətin 7 411-də (39,3%) t+2-də eyni və ya bir piksel yaxın nöqtədə yenidən aşkarlama var. >15 qrupunda 2 813 / 7 983 (35,2%). Qalanları səhv etiket kimi silmək olmaz. Zəifləmə, hərəkət və örtülmə də mümkündür. t+2 yalnız audit üçündür.

### Ən vacib yeni məlumat sınağı

1. [NASA VIIRS C2 təlimatındakı](https://www.earthdata.nasa.gov/s3fs-public/2025-06/VIIRS_C2_AF-375m_User_Guide_1.2.pdf) FireMask və keyfiyyət qatlarını mənbə peyk, kolleksiya, keçid vaxtı, gün sərhədi və grid üzrə tutuşduraq. Əvvəl 2019 və 2021-dən əvvəlcədən seçilmiş hadisələrdə uyğunluğu ölçək. Yanğın siyahısının boşluğu etibarlı mənfi yaratmır. Koordinat transformasiyası, saat qurşağı və məhsul uyğunluğu təsdiqlənməsə, məlum olmayanı saxlayıb təlimi dayandıraq.
2. Günlük müsbət üçün uyğun aktiv deteksiya, etibarlı mənfi üçün ən azı bir etibarlı yanğınsız quru müşahidəsi və heç bir aktiv deteksiya tələb edək. Bütün keçidlər buludlu, emalsız və ya qeyri-müəyyəndirsə, status naməlum qalsın. Su, zəif etimad və WSTS ilə ziddiyyət ayrıca qeydə alınsın. Aydın keçid bütün günün zəmanəti deyil. [VIIRS ilə əlavə namizəd ocaqların hava müşahidələri ilə müqayisəsi](https://www.sciencedirect.com/science/article/pii/S0034425725005607) müstəqil yoxlamanın dəyərini göstərir.
3. Q0 hazırkı model, Q1 yalnız t−4…t üçün gündəlik müşahidə bayraqları, Q2 yalnız təlimdə naməlum t+1 etiketlərini BCE və ranking-dən birlikdə çıxarmaq. Q1 və Q2 ayrı sınaqlardır. Sabahın keyfiyyətini girişə verməyək. Əsas AP bütün variantlarda orijinal maskada qalsın. İkinci nəticə ortaq etibarlı altçoxluqda olsun. Əhatəni il, məsafə və hadisə üzrə göstərək. Təkcə asan altçoxluqda artım qəbul edilməsin.
4. [TS-SatFire](https://www.nature.com/articles/s41597-025-06271-3) aktiv yanğın və yanmış ərazini ayrı tapşırıqlar kimi işləyir. Uyğun günlər üçün müstəqil perimetr və ya hava təsviri tapsaq, yüksək skorlu yanlış xəbərdarlıq, qaçırılmış müsbət və təsadüfi nəzarət nümunələrini model adı gizli şəkildə müqayisə edək. Eyni VIIRS mənbəyindən qurulmuş perimetr müstəqil sübut sayılmasın. Yanmış ərazi sərhədini aktiv piksel etiketi ilə avtomatik əvəz etməyək.

## 2–5. Sınaqların ardıcıllığı

| Sıra | Hipotez | Əsas nəzarət |
|---|---|---|
| 2 | Təkrar aşkarlama köməkçi çıxışla ortaq xüsusiyyətləri yaxşılaşdırır | Eyni əlavə itki ortaq çıxışda və ayrıca çıxışda |
| 3 | Beş gündə hərəkət siqnalını erkən qatlarda ötürmək faydalıdır | Eyni parametr sayı ilə temporal sürüşdürmə söndürülür |
| 4 | Küləklə uyğun qraf əlaqəsinə yumşaq üstünlük faydalıdır | Sıfır və tərs işarəli cəza. Tam PINN üçün yayılma sürətinin müşahidəsi çatışmır |
| 5 | Hadisəyə görə ekspert seçimi sabit çəkidən yaxşıdır | Eyni ekspertlər və sabit çəki. Qapı yalnız təlimdən kənar proqnozlarda öyrədilir |

[Metodların icra planı](wsts_methods_dec17.md) ayrıca verilib. [Əvvəlki dörd ansambl](wsts_ensemble_dev.md) H14.1-i 2020-də keçmədiyi üçün çevik ekspert seçimi ən sonda gəlir.

## Overfitting və qəbul qaydası

[H14 təlimində](wsts_h14.md) H14.1 üçün 6 seed-dən 3-də və 3 hadisə bölgüsünün hamısında son intervalda təlim AP-si artıb, validasiya AP-si azalıb. Dörd ölçmə nöqtəsi zəif zaman ayırdetməsi verir. [2020 müqayisəsində](wsts_independent_2020.md) fərq +0,001514, cüt 95% interval [−0,001472, +0,004130] olub. Üstünlük qeyri-müəyyəndir. Təkrar seçim özü də [overfitting yarada bilir](https://jmlr.csail.mit.edu/papers/v11/cawley10a.html).

- İlk nəzarət sınağında arxitekturanı saxlayıb təlimdəki 95 hadisəni üç xarici qrupa ayıraq. Hər qrup üçün yalnız qalan hadisələrdə daxili bölgülərlə addım sayını seçək. Eyni hadisənin pəncərələri birlikdə qalsın. Coğrafi və tarixcə üst-üstə düşən yanğınları metadata imkan verdikdə bir qrupda saxlayaq.
- Hər 85 addımda təlim və daxili validasiya AP, BCE, >15 AP və boş pəncərələrə düşən xəbərdarlıqları yazaq. Daxili orta BCE minimumundan 5% daxilində ən yüksək orta AP-ni, bərabərlikdə erkən addımı seçək. Qismən təlimdə addımları hadisə pəncərələrinin sayına uyğun azaldaq. Tam təlim üçün 680 addım yuxarı həddir. Hər iki AP düşəndə də son çəkiləri qəbul etməyək.
- Ən azı iki xarici bölgüdə və bərabər çəkili ortada nəzarəti keçən, >15 AP və sabit uzaq büdcədə orta düzgün aşkarlama sayı azalmayan variantı altı seed ilə təkrarlayaq. Bu filtr kəşfiyyat üçündür. Əsas ölçünü dəyişməyək.
- Hamısı artıq görülmüş dəstlərdir. Yeni hadisələrdə protokolu, modeli və müqayisəni əvvəlcədən sabitləyək. Bir əsas namizədlə bazanı cüt hadisə bootstrap-ı ilə müqayisə edək. 95% fərq intervalı sıfırı əhatə edirsə, üstünlük təsdiqlənməyib. Seed dəyişkənliyini ayrıca göstərək.

## Təkrar hesablama

Repo kökündə NumPy, SciPy və mövcud lokal keşlər ilə işləyir. Keş yolları skriptlərdə göstərilib. Böyük verilənlər və model çəkiləri bu hesabatın tərkibinə daxil deyil.

~~~text
python -m docs.wsts_cohort_labels
python -m docs.wsts_label_sensitivity
~~~
