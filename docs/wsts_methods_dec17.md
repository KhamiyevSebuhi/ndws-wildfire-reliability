# WildfireSpreadTS üçün dörd nəzarətli sınaq

İlk sınaqda bu gün aktiv olan piksellərin sabah yenidən aşkarlanmasını ayrıca çıxışa verməyi təklif edirəm. Əlavə məlumat tələb etmir və hazırda itkidən çıxarılan piksellərin köməkçi tapşırıq kimi dəyərini ölçür. Aşağıdakı dörd təklif hələ icra edilməyib. Məqalələr metodların əsasını verir, WSTS üzrə gözlənilən qazancı ölçmür.

## Ortaq müqayisə

[H14.1](wsts_h14.md) hadisələr üzrə ayrılmış üç bölgüdə həm orta, həm də birləşdirilmiş AP-yə görə öndə olub. Lakin bir piksel sürüşdürülmüş girişlərdə 15 pikseldən uzaq düzgün aşkarlamaların orta sayı 84,25-dən 59-a düşüb. Əlavə 2023 məlumatında [H13.3](wsts_h13.md) güclü müqayisə nöqtəsidir. Hər sınaqda yalnız H14.1 üzərində bir dəyişiklik edək və H13.3 nəticəsini ayrıca göstərək.

[Mövcud itki funksiyası](../src/wsts_ranking.py) bütün etibarlı piksellərdə çəkili BCE ilə seçilmiş piksellərdə cütlər üzrə sıralama itkisini birləşdirir. Sıralama əmsalı 0,25-dir. Seçilmiş piksel bugünkü ən yaxın aktiv pikseldən **5 pikseldən çox** uzaqdadır və əvvəlki dörd gündə həmin nöqtədə aşkarlama olmayıb. Sabahkı müsbət etiket peyk müşahidəsidir. Yanğının hansı yolla həmin nöqtəyə çatdığı bu etiketdən məlum deyil. [WildfireSpreadTS məqaləsi](https://papers.neurips.cc/paper_files/paper/2023/hash/ebd545176bdaa9cd5d45954947bd74b7-Abstract-Datasets_and_Benchmarks.html)

## 1. Təkrar və yeni aşkarlamalar üçün iki çıxış

[TS-SatFire](https://www.nature.com/articles/s41597-025-06271-3) aktiv yanğının aşkarlanması, yanmış ərazinin xəritələnməsi və inkişafın proqnozu üçün əlaqəli tapşırıqlar təqdim edir. Buradakı bölgü həmin məqalədən fərqlidir. [NDWS-dəki iki çıxışlı sınağı](ndws_persistence_spread_heads.py) WSTS-in beşgünlük tarixçəsinə uyğunlaşdırırıq.

- [Yükləyici](wsts_temporal_pilot.py) bu gün aktiv piksellərin sabahkı hədəfini −1 edir. Təkrar aşkarlama üçün ilkin fire[t+1] qatını həmin koordinatlarda ayrıca saxlayın. −1-i sıfıra çevirmək səhv etiket yaradar. Əsas hədəf, maska və sıralama itkisi dəyişməsin.
- A adi H14.1-dir. B eyni loqitə, C ayrıca 1×1 çıxışa bugünkü aktiv piksellər üzrə sabahkı aşkarlamanın orta BCE itkisinin 0,05 mislini əlavə edir. B−A əlavə nəzarət siqnalını, C−B çıxışların ayrılmasını yoxlayır. 0,05 əvvəlcədən seçilən sınaq çəkisidir. C-də əmsal sıfır olanda eyni başlanğıc, paket sırası və təsadüfiliklə əsas loqit və qradiyentlər A ilə uyğun gəlməlidir. Köməkçi çıxış inferensiyada əsas skora qarışmır.
- Təkrar aşkarlama AP-sini və əsas AP-ni ayrıca ölçək. Birinci artır, ikinci azalırsa, ortaq qatlarda tapşırıqların bir-birinə mane olması ehtimalını yoxlamaq üçün hər iki BCE hissəsinin dekoder qradiyentləri arasındakı kosinusu izləyək. [Say üzrə əlavə tapşırıqda](wsts_v1_count_pairs.md) köməkçi göstərici yaxşılaşsa da əsas AP azalmışdı.

## 2. Girişdən asılı ekspert qarışığı

[Jacobs və həmmüəllifləri](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) girişə görə ekspert seçimini öyrənən model təklif ediblər. [Əvvəlki WSTS sınağında](wsts_hybrid.md) məsafə həddi iki logistik modeli sərt ayırırdı. Altı daxili müqayisədə üstünlük olsa da, validasiyada və ilkin 2023 dəstində nəticə pisləşdi.

- Hər təlim bölgüsündə öz H14.1 modelini donduraq. Birinci ekspert onun loqiti, ikinci isə həmin loqitə son dörd günün ən yaxın aşkarlamasına məsafədən hesablanan düzəliş əlavə edən sadə xətti model olsun. Tarixçə boşdursa düzəlişi sıfırlayaq.
- İki loqitin çəkili ortasını götürək. İkinci ekspertin çəkisini bir pəncərə üzrə bugünkü aktiv piksel sayının loqarifmindən və dünənlə bugünkü maskaların kəsişməsinin birləşməyə nisbətindən hesablayan siqmoid funksiya öyrədək. Hər iki maska boşdursa nisbəti sıfır götürək. Nəzarətdə yalnız sabit çəki öyrənilsin. Hər iki variant üçün ekspert düzəlişini və çəkini daxili bölgülərdə modelin təlimdə görmədiyi hadisələrin proqnozları üzərində uyğunlaşdıraq.
- Hadisələr üzrə çəkilərin paylanmasını və ən böyük üç hadisəni çıxardıqdan sonra AP fərqini göstərək. Çəkilər demək olar həmişə eyni ekspertə yönəlirsə, əlavə seçim mexanizminin faydası şübhəlidir. Hadisə identifikatoru və il girişə daxil edilməsin.

## 3. Külək istiqaməti üzrə yumşaq fiziki məhdudiyyət

[Yanğının yayılma parametrlərinin fiziki modellə öyrənilməsi](https://arxiv.org/abs/2406.14591) şərh edilə bilən yayılma modelinə əsaslanır. WSTS üçün daha zəif fərziyyəni sınayaq. Digər amillər sabit qalanda külək istiqamətindəki qraf əlaqəsi əks istiqamətdəkindən az çəki almaya bilər. [Əvvəlki sınaq](wsts_band_trials.md) əlaqə loqitinə müsbət əmsallı istiqamət termini əlavə etmişdi. Əlavə 2023 üzrə AP fərqinin intervalı sıfırı əhatə edirdi.

- Yalnız ən yaxın məsafə zolağında etibarlı, sıfırdan fərqli küləkli əlaqələr üçün qapının normallaşdırmadan əvvəlki loqitini iki dəfə hesablayaq. Eyni əlaqədə istiqamət uyğunluğunu əvvəl +|a|, sonra −|a| qoyaq. Digər girişlər dəyişməsin. İtkiyə 0,01 × orta max(0, loqit(−|a|) − loqit(+|a|)) əlavə edək. Uyğun əlaqə yoxdursa cəza sıfırdır.
- Eyni hesablamanı sıfır əmsalla və işarələri tərsinə çevrilmiş cəza ilə müqayisə edək. Əvvəlcə xəritənin oxlarını və külək vektorunun istiqamətini sintetik şərq küləyi nümunəsi ilə yoxlayaq. Əks cəza da eyni qazancı verirsə, fiziki izah zəifləyir.
- Bu, qrafın bir girişə həssaslığını yoxlayır. Relyef, müşahidə boşluqları və uzaq aşkarlamalar səbəbindən yekun proqnoza sərt istiqamət və ya maksimum məsafə həddi qoymayaq. Yaxın zolaqda düzəlişin >15 piksel üzrə itkilərini ayrıca göstərək.

## 4. Məkan xüsusiyyətlərinin günlər arasında ötürülməsi

[Lin və həmmüəlliflərinin TSM üsulu](https://openaccess.thecvf.com/content_ICCV_2019/papers/Lin_TSM_Temporal_Shift_Module_for_Efficient_Video_Understanding_ICCV_2019_paper.pdf) kanalların bir hissəsini qonşu zaman addımlarına keçirir. [Əvvəlki ConvGRU sınağında](wsts_convgru.md) bütün qiymətləndirmə dəstlərində uzaq AP və ilk 1%-də əhatə azalmışdı. Burada məlumatı günlər arasında daha erkən mərhələdə ötürməyi sınayaq.

- Əsas beşgünlük giriş saxlanılsın. Paralel kiçik qolda beş gündəlik maskanı eyni çəkilərlə emal edək. 32×32 ölçüdə 16 kanaldan dördünü əvvəlki günün müvafiq kanalları ilə əvəz edək. İlk gün üçün sıfır istifadə edək. Sonrakı ortaq 3×3 konvolyusiyadan sonra günləri ardıcıllıqla birləşdirib sıfırdan başlayan 1×1 proyeksiya ilə eyni ölçülü U-Net qatına əlavə edək.
- Nəzarətdə eyni qolu kanalları dəyişmədən işlədək. Bu müqayisə əlavə parametr sayını sabit saxlayır. Ayrı diaqnostikada yalnız həmin qolda əvvəlki dörd günün sırasını çevirək, bugünkü maskanı saxlamalıyıq. Qazanc dəyişmirsə, zaman sırasının əsas səbəb olduğu nəticəsini çıxarmayaq.
- Beş günlük ortaq emalın GPU vaxtını ölçək. Bir günlük müşahidə boşluğu hərəkət təəssüratı yarada bilər. Arada boş maskası olan pəncərələr üçün AP və müsbət piksel sayını ayrıca verək.

## Davam qərarı

Əvvəl hadisələr üzrə üç bölgüdə seed=48 və bölgü ölçüsünə mütənasib addım sayı ilə yoxlayaq. Eyni hadisənin üst-üstə düşən pəncərələri ayrılmasın. Əsas meyar üç bölgünün bərabər çəkili AP ortasıdır. Həm H14.1-i, həm də müvafiq nəzarəti bu göstəricidə keçən və ən azı iki bölgüdə H14.1-dən üstün olan variantları təkrarlayaq. Bu seçim qaydası kəşfiyyat üçündür.

Tam sınaqda 95 hadisə, 566 pəncərə, 680 addım, paket ölçüsü 8, dropout 0,15 və [auditdəki](wsts_data_review_dec17.md) daxili seçim qaydası saxlanılsın. 42–44 və 45–47 toxum qruplarının nəticələrini ayrıca verək. AP fərqi üçün hadisələri cüt şəkildə 2 000 dəfə təkrar seçib 95%-lik interval hesablayaq. İlk 1% daxilində ümumi və >15 piksel üzrə düzgün aşkarlamaları, həmçinin sabit uzaq xəbərdarlıq büdcəsində nəticəni göstərək. İnterval təlim toxumları və çoxsaylı sınaqlar üzrə qeyri-müəyyənliyi əhatə etmir. [Əvvəldən araşdırılmış illər](wsts_experiment_ledger.md) inkişaf məlumatı kimi qalır.
