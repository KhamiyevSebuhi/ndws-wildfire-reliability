# Sabah yeni müşahidə ediləcək yanğın üçün hansı arxitekturanı sınayaq?

6 dekabr 2026. NDWS-də hazırkı giriş bir günə aid 12 rasterdir. Hədəf əvvəlki maskada məlum və yanmayan, növbəti gündə isə yanğın müşahidə olunan pikseldir. Buna görə eyni sensor, eyni maska tərifi və eyni train/validation/test protokolu müqayisə üçün vacibdir.

## Ədəbiyyatda ölçülən nəticələr

| Tədqiqat | Nə ölçülüb | Bizə hansı sualı cavablandırır? |
|---|---|---|
| Fitzgerald və b., ICMI 2023 | NDWS 64×64, 12 kanal, test, yalnız yeni yanğın üçün F1. U-Net 0.271, attention U-Net 0.307, WPN 0.310. Eyni WPN üçün bütün yanğın piksellərində F1 0.401. | Ən yaxın xarici müqayisə budur. Yeni piksel maskasının özündə çətinlik görünür. 3 kanallı attention U-Net də 0.309 verir. Müəlliflər mərkəzdə proqnozların yığılmasını ayrıca göstərir. Bizim threshold validation-da seçilib, müqayisəni test protokolu ilə yekunlaşdırmaq lazımdır. [Cədvəl 3 və 5, Əlavə A](https://par.nsf.gov/servlets/purl/10526617) |
| Zhou və b., 2025 | NDWS testində 3 seed ortalaması, ümumi yanğın AUC-PR. U-Net 0.2739, Swin-UNet 0.2803. Parametr sayı müvafiq olaraq 0.353M və 25.995M. | Böyük transformer bu müqayisədə təxminən 74 dəfə çox parametrlə 0.0064 mütləq AUC-PR qazanır. Bizim AP-new ayrıca ölçülməlidir. [Cədvəl 1 və 2](https://doi.org/10.1029/2024JH000409) |
| Gerard və b., NeurIPS 2023 | WildfireSpreadTS, 375 m VIIRS, sabahkı aktiv yanğın üçün test AP. Bir günlük ən yaxşı U-Net 0.341, çoxgünlük ən yaxşı U-Net 0.344, ConvLSTM maksimum 0.310, beş günlük vegetation + fire ilə U-TAE 0.372. U-TAE bütün feature-larla 0.321-ə düşür. | Həqiqi tarixçə varsa temporal attention sınağa dəyər. Daha çox kanal və ya recurrent ad daşıyan modul özü qazanc zəmanəti vermir. [Bölmə 5.2–5.5](https://proceedings.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf) |
| AFSeq, oktyabr 2026 preprinti | Üç region üzrə hadisə əsaslı ayrıca dataset. Bir kadrlı ConvNeXt 0.254 ± 0.037, beş günlük ConvLSTM 0.302 ± 0.028, UTAE-AR 0.382 ± 0.022. Müxtəlif bölmələr üzrə sabahkı aktiv yanğın AP-si. | Sualı belə qurmaq olar: eyni tarixçə veriləndə adi channel-stack-dən sonra temporal model əlavə qazanc gətirirmi? Müəlliflər gələcək meteoroloji müşahidə, GFS proqnozu və bugünkü havanı davam etdirməni ayrıca müqayisə edir. [Cədvəl S10, S13](https://arxiv.org/html/2610.38086v1) |

## İndiki datada iki yoxlanıla bilən hipotez

**1. Əvvəlcə səhnədə nə qədər yeni yanğın görünəcəyini öyrətmək.** Eyni encoder-in məkan üzrə orta və maksimum qiymətlərindən kiçik bir regressiya başlığı hazırlamaq olar. Təlim hədəfi hər 64×64 səhnədə məlum yeni yanğınların sayının `log1p` qiymətidir. İlk sınaqda köməkçi başlıq yalnız təlimdə işləyir, əsas heatmap çıxışı hazırkı qaydada qalır. Mövcud model imic üzrə geniş yayılacaq hadisələrə aşağı skor verirsə, bu əlavə siqnal səhnələrarası sıralamanı düzəldə bilər.

Bu hipotez üçün lokal train və validation massivlərindən hesablanan nəticə:

| Ölçü | Train | Validation |
|---|---:|---:|
| Səhnə sayı | 14 979 | 1 877 |
| Sıfır yeni yanğın müşahidə olunan səhnə | 2 080 | 248 |
| Median yeni yanan piksel / səhnə | 14 | 15 |
| Ən çox yeni yanğın olan 10% səhnədə bütün müsbət piksellərin payı | 50.70% | 53.51% |
| Bugünkü sahənin və sabahkı yeni piksel sayının `log1p` qiymətləri arasında Pearson korrelyasiyası | 0.604 | 0.604 |

Əlavə CPU sınağında modeli 14 979 train səhnəsində öyrədib 1 877 validation səhnəsində yoxladım. Yalnız bugünkü yanğın sahəsi ilə sıralama sabahkı yeni piksel sayı ilə Spearman ρ=0.5881 verdi. Bu sıralamada ilk 188 səhnəyə bütün yeni piksellərin 34.42%-i düşdü. Bugünkü yanğın sahəsi, dörd-qonşuluqda sərhəd uzunluğu və əvvəlki maskada naməlum hissənin payı ilə kiçik ağac ansamblı ρ=0.6030 və 33.26% verdi. Eyni modelə on mühit kanalının səhnə üzrə ortalamaları əlavə edildikdə ρ=0.6965 və 35.62% alındı. Bu on kanal küləyin bucağını və əvvəlki maskanı çıxmaqla qalan xam rasterlərdir. Sadə pilot çatışmayan hava üçün ayrıca imputasiya tətbiq etmir. Model sklearn `HistGradientBoostingRegressor`, hədəf `log1p(count)`, 70 iterasiya, 7 yarpaq, learning rate 0.08, L2 2, erkən dayandırma söndürülmüş, seed 7. Bunlar səhnə sıralaması nəticələridir. Mövcud U-Net-in bu siqnalı nə dərəcədə istifadə etdiyini ölçmək üçün onun hər səhnə üzrə skor cəmini eyni iki metrikdə yoxlamaq lazımdır.

Bu 53.51% sabahın etiketinə görə sıralandığı üçün proqnoz dəqiqliyi kimi istifadə oluna bilməz. İtkiyə daxil edilən say növbəti gün müşahidə edilən sahədən asılıdır. Məlum sahəsi az olan səhnələrdə həssaslıq analizi edilməli, sabahkı etibarlılıq maskası yalnız təlim hədəfinə və qiymətləndirməyə tətbiq edilməlidir. Uğur ölçüləri bütün piksellər üçün qlobal AP-new, müsbət pikseli olan səhnələr üçün səhnədaxili AP və sabit büdcə ilə uzaq zonada tapılan yanğın sayıdır. Qlobal artım, səhnədaxili nəticə sabit qalanda, xəbərdarlıqların səhnələr arasında yaxşı paylandığını göstərər.

**2. Bütün bugünkü mənbələrdən gələn istiqamətli siqnalı toplamaq.** Cari məsafə kanalı ən yaxın aktiv pikseli təsvir edir. Eyni məsafədə yerləşən iki namizədin bir tərəfində bütöv cəbhə, digərində bir tək piksel ola bilər. Hər namizəd ətrafında, məsələn, 1–3, 4–8 və 9–16 piksellik halqalarda müşahidə olunan aktiv piksel sıxlığını hesablamaq olar. İkinci variant hər halqanı səkkiz bucaq sektoruna bölür. Üçüncü variant məsafə, relyef və yoxlanmış külək komponentlərinə əsasən sektorları kiçik şəbəkə ilə çəkiləndirir. Bu qiymətlər hazırkı məsafəli modelin logit-inə əlavə edilən korreksiya yaradır. Sərhəddə sıxlığı müşahidə olunan qonşu sayına bölmək və örtüyü ayrıca saxlamaq vacibdir.

Bu təklif 2016-cı ildə video/stereo üçün təqdim edilən girişə bağlı lokal filtrləri, 2023-cü ildə yağıntı üçün yaradılan NowcastNet-in daşınma və lokal dəyişməni ayrı modelləşdirmək fikri ilə birləşdirir. Yanğında meteoroloji adveksiya qanunu və ya alovun kütləsinin qorunması fərz edilmir. Məhdud bucaq/radius filtrləri seçilir ki, istiqamət və mənbə sıxlığının ayrıca nə verdiyi ölçülsün. Eyni əməliyyat riyazi olaraq qonşuluq üzrə mesaj toplamasına uyğundur. Öyrənilmiş fizika simulyatorlarında tətbiq edilən qraf quruluşu bu hipotez üçün tələb olunmur. [Dynamic Filter Networks, NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/8bf1211fd4b7b94528899de0a43b9fb3-Abstract.html) · [NowcastNet, Nature 2023](https://www.nature.com/articles/s41586-023-06184-4) · [Graph Network-based Simulators, ICML 2020](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html)

Birinci nəzarət eyni model və loss ilə izotrop halqa sıxlığıdır. İkinci sınaq istiqamətli sektorları əlavə edir. Sonra dinamik çəkilərin təsiri ayrıca ölçülür. Külək rasterinin kompas konvensiyası məlum olduqdan sonra bir şimal və bir şərq sintetik nümunəsi ilə mənbə–hədəf işarəsi yoxlanmalıdır. Mərkəz/xarici zona, 5 pikselə qədər/uzaq zona və eyni sayda xəbərdarlıq üzərində fərqlər yazılmalıdır. Həm sahə başlığı, həm də sektorlar ayrıca fayda göstərərsə birləşdirilməlidir.

## Zaman ardıcıllığı gələndə

Bugünkü 12 kanal ayrı-ayrı ölçüləri bildirir. Onları gün kimi LSTM-ə ötürmək kanal sırasına fiziki zaman mənası yükləyər. Bir kadr üzərində təkrar tətbiq edilən şəbəkə qurmaq olar, amma həmin iterasiyaların bir saat və ya bir günə uyğun gəldiyini yoxlamaq üçün aralıq müşahidələr lazımdır. Earthformer-in zaman və məkan üzrə attention-u tarixi müşahidə kubları üçün hazırlanıb. Bu arxitekturanı sınamaq üçün hadisəyə aid eyni coğrafiyada ən azı iki həqiqi günün müşahidəsini əldə etmək lazımdır. [Earthformer, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/a2affd71d15e8fedffe18d0219f4837a-Paper-Conference.pdf)

Mümkün ardıcıllıq bir günlük model → eyni hədəf tarixləri üçün 3–5 günlük maskaları əlavə kanal edən eyni model → eyni məlumatla U-TAE və ya ConvLSTM-dir. Hər müqayisədə hadisə split-i, mövcud proqnoz buraxılış vaxtı, hədəf tarixi və yeni yanğın maskası sabit saxlanmalıdır. Tarix və coğrafi açar olmadan fayl sırasındakı ardıcıl TFRecord nümunələrini eyni yanğının günləri qəbul etmək elmi baxımdan əsaslandırılmır. WildfireSpreadTS müxtəlif uzunluqda tarixçə verilən modellər üçün qiymətləndirilən tarixləri məhz bu səbəblə eyniləşdirir. [WildfireSpreadTS, §5.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
