# Sabah yeni görünən yanğın pikselləri üçün hansı modeli quraq?

**Qərar.** Tək model üçün başlanğıc nöqtəsi məsafə kanallı, uzaq pozitivlərə əlavə çəki verən U-Net-dir. İlk yeni arxitektura sınağında modelə yaxınlıqdakı bütün aktiv piksellərin sayı və yerləşdiyi istiqamət haqqında məlumat verək. Bundan əvvəl checkpoint seçimini əsas hədəfimiz olan AP-new ilə uyğunlaşdıraq. Mövcud ən yaxşı ansamblı ayrıca müqayisə üçün saxlayaq.

## Ən güclü tapıntı xəritənin necə seçilməsi ilə bağlıdır

Google-un açıq ixrac kodunda nümunənin mərkəzini seçən `detection` qatı hədəf zaman pəncərəsinin MODIS yanğın maskasından alınır. Girişdəki əvvəlki yanğın maskası ayrıca, daha əvvəlki pəncərədən hesablanır. Nümunə seçən funksiya yalnız müsbət aşkarlama nöqtələrini götürür. Davam edən yanğınları ayıran mərhələ əvvəlki maskada da yanğın tələb edir. Konkret Kaggle buraxılışının bütün ixrac parametrləri ilə cari açıq kodun bit səviyyəsində eyniliyi təsdiqlənməyib. Bununla belə, lokal fayllarda da mərkəz təsiri birbaşa ölçülür. Təsadüfi əraziyə xəbərdarlıq vermək istəyiriksə, gələcək müşahidəyə görə belə mərkəz seçmək mümkün olmayacaq. [İxrac kodunda zaman pəncərələri və seçim](https://github.com/google-research/google-research/blob/master/simulation_research/next_day_wildfire_spread/data_export/export_ee_data.py#L120-L131) · [Müsbət nümunələrin seçilməsi](https://github.com/google-research/google-research/blob/master/simulation_research/next_day_wildfire_spread/data_export/export_ee_data.py#L212-L233) · [Davam edən yanğın filtri](https://github.com/google-research/google-research/tree/master/simulation_research/next_day_wildfire_spread)

**Lokal sınaq.** 14 979 train xəritəsində sadə tezlik cədvəlləri quruldu. Hər qrup üçün train-dəki yeni yanğın tezliyi 20 piksellik ümumi train prioru ilə hamarlaşdırıldı. 1 877 validasiya xəritəsində xam `PrevFireMask == 0` və məlum sabah etiketi olan 7 342 003 piksel qiymətləndirildi. Müsbət pay 1,132%-dir. Aşağıdakı modellərdə heç bir neyron şəbəkəsi öyrədilməyib. AP bərabər skorlu bütün nümunələri bir yerdə hesablayır. Top 1% sütunları son skorda bərabərlik olduqda gözlənilən düzgün seçim sayıdır, ən yaxın tam ədədə yuvarlaqlaşdırılıb. [Təkrar işlədilə bilən skript](ndws_spatial_audit.py)

| Piksel haqqında məlum olan | AP-new | Top 1%-də düzgün | Onlardan >5 piksel uzaqda |
|---|---:|---:|---:|
| Xəritənin mərkəzinə məsafə | 0.1044 | 16 082 | 7 789 |
| Yalnız sətir və sütun | 0.1482 | 17 616 | 8 492 |
| Ən yaxın aktiv pikselə məsafə, intervallara bölünmüş | 0.0878 | 13 566 | 0 |
| Eyni məsafə + bugünkü aktiv piksellərin ümumi sayı | 0.1005 | 13 604 | 0 |
| Eyni iki əlamət + 17×17 qonşuluqda aktiv piksel sayı | 0.1063 | 14 073 | 0 |
| Yanğına və mərkəzə məsafə | 0.1688 | 18 231 | 3 801 |
| Yanğına və mərkəzə məsafə + aktiv piksellərin ümumi sayı | 0.1914 | 19 507 | 5 217 |

Layihədə əvvəl ölçülən fasiləsiz `1/(1+d)` bazasının AP-new nəticəsi 0.0942-dir. Burada intervallı məsafə eyni qrup daxilində bir neçə məsafəyə eyni skor verir. Mərkəzi 32×32-də validasiya üzrə 57 965 / 1 815 156 piksel (3,19%), kənarda 25 123 / 5 526 847 piksel (0,455%) yeni yanğındır. Sıfırdan sayılan (31,31) koordinatında bu tezlik train-də 9 818 / 11 858 (82,8%), validasiyada 1 279 / 1 516 (84,4%) olub. Bu faiz yalnız həmin mövqedə əvvəl yanğın görünməyən, sabah etiketi məlum piksellərə aiddir. Xəritə mərkəzinin bu qədər güclü olması modelin qazancının hansı hissəsinin buradan gəldiyini ölçməyə əsas verir. AP-ləri bir-birindən çıxmaqla bu payı müəyyən etmək olmur.

![Train və validasiyada hər mövqe üzrə müşahidə olunan yeni yanğın tezliyi](ndws_center_prior.png)

## Niyə daha böyük arxitektura ilk seçim deyil?

- Job 45-də məsafəli U-Net 0.2755 AP-new və 0.3334 F1-new aldı. Küləkli variantda AP-new 0.2734-ə endi, amma eyni 73 420 xəbərdarlıqda uzaqdakı düzgün seçimlər 8 718-dən 11 000-ə qalxdı. Cəmi düzgün seçim 24 747-dən 24 758-ə dəyişdi. Külək daha çox uzaq piksel seçməyə səbəb ola bilər. Bunun istiqamət dəqiqliyindən gəldiyini göstərmək üçün hər modelin uzağa ayırdığı xəbərdarlıq sayını və yalnız uzaq qrup daxilində sabit büdcədə precision-u ölçmək lazımdır. Sərt yaxın/uzaq çıxışları 0.2630 AP-new aldı.
- Fitzgerald və həmkarlarının eyni datasetdə 64×64, 12 kanallı testində yeni yanğın F1-i U-Net-də 0.271, Attention U-Net-də 0.307, WPN-də 0.310 olub. Onların kodu naməlum etiketi olan xəritəni tam çıxarır. Biz məlum pikselləri saxlayırıq. Eyni filtri öz validasiyamıza tətbiq edəndə 537 xəritə və 14 642 yeni yanğın pikseli çıxır. Bu qədər böyük nümunə fərqi iki modeli yalnız yekun rəqəmə görə sıralamağa imkan vermir. [Məqalə](https://doi.org/10.1145/3577190.3614116) · [Müəlliflərin data kodu](https://github.com/jfitzg7/paying-attention-to-wildfire/blob/main/datasets.py)
- Eyni NDWS-də daha böyük Swin və U-Net müqayisəsində bütün yanğınlar üzrə AUC-PR fərqi təxminən 0.0064-dür. Digər tərəfdən, WildfireSpreadTS layihəsi bir neçə həqiqi gündən alınan müşahidələri ayrı data rejimi kimi yoxlayır. Bizdəki 12 kanal bir günün müxtəlif dəyişənləridir. Ardıcıl günlər olmadan ConvLSTM-in zaman yaddaşından qazanc gözləmək üçün bu nəticələr dəlil vermir. [Zhou və b.](https://doi.org/10.1029/2024JH000409) · [WildfireSpreadTS](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
- Fiziki müşahidələr mənbə yanğınının sahəsinə baxmağı əsaslandırır. NDWS-də uzaq yeni pikselin hər biri ayrıca közlə alışma kimi şərh edilə bilməz. Peyk keçidinin vaxtı, maska boşluğu və əvvəl aşkarlanmayan yanğın da eyni etiketi yarada bilər. Əlavə olunan modulun çıxışı yayılma istiqamətinə həssas proqnoz kimi qiymətləndirilməlidir. [Storey və b.](https://doi.org/10.1071/WF19124) · [MODIS alqoritmi](https://pmc.ncbi.nlm.nih.gov/articles/PMC6110110/)

## GPU sınaqlarının sırası

| Sıra | Tək dəyişiklik | Qərarı hansı müqayisə verir? |
|---|---|---|
| 0 | Eyni məsafəli modeldə hər epoch həm AP-all, həm AP-new yaz. İki qayda ilə seçilən checkpoint-i eyni təlimdə saxla. | Reponun cari təlimi AP-all-a görə dayanır. Əvvəlki lab nəticələrinə körpü üçün əvvəlki seçim qaydasının nəticəsini də saxla. Sonrakı modellərdə eyni AP-new qaydası və patience istifadə et. |
| 1 | Bugünkü yanğının lokal sıxlığını məsafəli U-Net-ə əlavə et. Məsələn, 5×5 və 17×17 pəncərədə məlum piksellər üzrə aktiv piksel payı və məlumluq payı. | İki eyni məsafəli pikselin yaxınlığındakı aktiv sahənin böyüklüyünü ayırmaq faydalıdırmı? Lokal sıxlıq, ümumi aktiv say və maskanın məlumluğu ayrıca ablyasiya olunsun. |
| 2 | Eyni radial pəncərələri istiqamət sektorlarına ayır. Sektorlar üzrə aktiv piksel sayını çıxar. Əvvəl sabit qarışdırma, sonra külək vektoru və yamacdan asılı yüngül qarışdırma sına. Nəticəni mövcud bir çıxışın logitinə qalan düzəliş kimi əlavə et. | Eyni radiuslu istiqamətsiz bazanı və oxşar parametr sayını saxla. Dondurulmuş modeldə istiqaməti dəyişmək həssaslığı, uyğun qruplarda küləyi təsadüfi qarışdırmaq əlavə proqnoz siqnalını yoxlayır. Yenidən öyrədilən sərbəst model sabit 180° çevirməni geri öyrənə bilər. |
| 3 | Ayrı təcrübədə eyni encoder-dən xəritədəki yeni yanğın sayını (log1p) proqnozlaşdıran köməkçi çıxış əlavə et. Əsas çıxış piksel xəritəsi qalır. | Xəritələrin 10%-ində yeni yanğınların 53,5%-i toplanır. Ümumi AP və hər xəritənin daxilində sabit xəbərdarlıq büdcəsi ilə qazancı ayır. Yalnız birinci artarsa, model daha aktiv hadisələri seçməyi yaxşılaşdırıb. |
| 4 | Namizəd qalibdirsə, əvvəlcədən bağlanmış üç seed üzrə əsas modelə qarşı təkrar et. Sonra yalnız qalibi və dondurulmuş müqayisə modelini testdə qiymətləndir. | Eyni xəritələr üzərində cütləşdirilmiş fərq və interval, əlavə olaraq seed-lər üzrə nəticə. Hadisə identifikatoru varsa hadisə səviyyəsində bloklardan istifadə et. |

3-cü sınağın CPU pilotunda bugünkü aktiv sahə ilə sıralama sabahkı yeni piksel sayı ilə Spearman ρ=0.5881 verdi. Bugünkü maskanın ölçüləri və mühit rasterlərinin ortalamaları ilə train-də öyrədilən kiçik ağac ansamblı validasiyada ρ=0.6965 aldı. Bu pilot yalnız hansı xəritələrdə daha çox yeni yanğın müşahidə edildiyini ölçür. Xəritənin daxilində piksel yerləşimini qiymətləndirmək üçün ayrıca sınaq lazımdır. [Pilotun xüsusiyyətləri və konfiqurasiyası](research_architectures.md)

**Mərkəz yoxlaması.** Hər namizəd üçün mərkəzdə və kənarda AP, müsbət pay və top seçimləri yaz. Tam 64×64 xəritəni kiçik məsafəyə sürüşdürüb eyni coğrafi piksellərdə, ortaq daxili sahədə ilkin və geri sürüşdürülmüş proqnozları müqayisə et. Sərhədin doldurulma təsirini ayrıca nəzərə al. Daha güclü gələcək sınaq xəritələri yalnız bugünkü yanğına əsasən seçmək və sabah yanğın görünməyən xəritələri də saxlamaqdır. Hazır TFRecord-ları sürüşdürmək həmin xarici sınağın yerini tam tutmur.

**Uğurun tərifi.** Heatmap sıralaması üçün əsas ölçü AP-new-dir. Top 1%-də tutulan yeni piksellər, uzaq zonanın daxilində precision, hər xəritə daxilində tutulan yanğın payı və yeni yanğınsız 248 xəritəyə düşən yanlış xəbərdarlıqlar praktik nəticəni izah edir. F1 üçün hədd validasiyada seçilib testdə dondurulur. Heatmap-də rəngi faiz ehtimalı kimi göstərmək üçün ayrıca ayrılmış kalibrasiya məlumatında reliability diagram və Brier score ölçülməlidir. Benchmark daxilində kalibrasiya gələcək aşkarlama əsasında seçilməmiş bütün coğrafi ərazilər üçün kalibrasiyanı təmin etmir.

Lab çıxışlarında hazırkı müqayisə nöqtəsi tək model üçün 0.2755, ansambl üçün 0.2804 AP-new-dir. Birinci mərhələdə məqsəd 0.2755-lik tək modelə qarşı bir neçə seed-də təkrarlanan artımdır. 0.30 AP-new komanda üçün sınaq hədəfi ola bilər. Bu audit 0.90 AP-new üçün empirik əsas vermir. Accuracy ayrıca göstəricidir və bütün pikselləri mənfi seçən model burada 98,87% alır.

**Daha böyük sıçrayış üçün data seçimi.** İki və ya daha çox tarixi yanğın maskası əldə edilərsə, eyni tarixli hadisələrdə əvvəlcə tək gün, sonra əvvəlki günləri kanal kimi əlavə edən eyni CNN, sonda temporal attention və ya ConvLSTM müqayisə edilsin. Sabahın meteoroloji sahəsi giriş olacaqsa, yalnız proqnoz verilən anda mövcud olmuş arxiv hava proqnozu ilə işləmək lazımdır. Bu ayrıca tədqiqat rejimidir. Hazır NDWS validasiya AP-new ilə həmin rejimin ədədlərini eyni cədvəldə qalib təyin etmək üçün istifadə etmək düzgün olmaz.

Ətraflı mənbə qeydləri [arxitekturalar](research_architectures.md), [qiymətləndirmə](research_evaluation.md) və [yanğın fizikası və Kaggle modelləri](research_fire_physics.md) fayllarındadır.
