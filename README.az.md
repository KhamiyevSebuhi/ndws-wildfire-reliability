[![Növbəti gün üçün yanğın proqnozu](docs/media/wildfire.gif)](https://ndws-wildfire.pages.dev/)

<p align="center">
  <a href="https://ndws-wildfire.pages.dev/"><strong>ndws-wildfire.pages.dev</strong></a>
  &nbsp; · &nbsp; <a href="https://ndws-wildfire.pages.dev/assets/paper.pdf">Məqalə</a>
  &nbsp; · &nbsp; <a href="https://ndws-wildfire.pages.dev/assets/slides.pdf">Slaydlar</a>
  &nbsp; · &nbsp; <a href="#validasiya-nəticələrini-yoxlamaq">Nəticələri yoxla</a>
  &nbsp; · &nbsp; <a href="README.md">English</a>
</p>

## Model harada yanılır?

Peyk müşahidələri bu gün yanğının harada göründüyünü göstərir. Biz bu məlumatı hava şəraiti, relyef, bitki örtüyü və əhali sıxlığı ilə birlikdə istifadə edərək sabah hansı ərazilərdə yanğın görünəcəyini proqnozlaşdırırıq. Model xəritənin hər pikselinə ayrıca skor verir.

Tədqiqatda iki sualı araşdırdıq. Eyni yanğın xəritənin kənarında görünəndə onu tapmaq nə qədər çətinləşir? Yalnız məhdud sayda xəbərdarlığı yoxlaya biliriksə, hansı ərazilər diqqətdən kənarda qalır?

Aşağıdakı iki xəritədə ertəsi gün yanan piksellərin sayı demək olar ki, eynidir. 291-ci xəritədə yanğın piksellərinin üçdə ikisindən çoxunu tapdı. 620-ci xəritədə isə hər səkkiz pikseldən yalnız birini aşkarladı.

[![Bugünkü yanğın, Proximity U-Net proqnozu və sabahkı müşahidə. 291-ci xəritədə 90 pikseldən 62-si, 620-ci xəritədə 88-dən 11-i tapılıb.](docs/media/explorer.png)](https://ndws-wildfire.pages.dev/#explorer)

*Narıncı piksellər müşahidə olunan yanğını göstərir. Orta sütunda açıq rəng modelin daha yüksək skor verdiyi yerləri göstərir.* [Xəritələri araşdırın](https://ndws-wildfire.pages.dev/#explorer)

620-ci xəritənin yuxarı hissəsində ertəsi gün yanğın görünür. Model yüksək skorları əsasən əvvəlki ocağın ətrafına verib. Bu fərqin başqa xəritələrdə də təkrarlanıb-təkrarlanmadığını yoxladıq.

<details>
<summary><strong>98.63% dəqiqliklə bütün yanğınları necə qaçırmaq olar?</strong></summary>

Validasiyada müşahidə olunan 7 500 385 pikseldən yalnız 102 594-də növbəti gün yanğın görünüb. Hər yeri yanğınsız qəbul edən model 98.63% düzgün cavab verər, amma heç bir yanğını tapmaz.

**Precision** xəbərdarlıqların hansı hissəsinin doğru olduğunu, **recall** isə yanan piksellərin hansı hissəsini tapdığımızı göstərir. F1 bu iki göstəricini birləşdirir. 291-ci xəritədə 35 yanlış xəbərdarlıqla F1 0.663, 620-ci xəritədə isə 18 yanlış xəbərdarlıqla 0.188 oldu.

</details>

## Rəsmi test nəticələri

[NDWS](https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread) dəstində 14 979 təlim, 1 877 validasiya və 1 689 test nümunəsi var. Hər xəritə 64 × 64 pikseldən ibarətdir. Bir piksel təxminən 1 km² ərazini əhatə edir.

| 1 689 test xəritəsi | Proximity U-Net | Dörd modelin ortası |
|:---|---:|---:|
| Ümumi AP | 0.37176 | **0.38207** |
| Yeni yanğınlarda AP | 0.28682 | **0.29375** |
| Uzaq yeni yanğınlarda AP | **0.20513** | 0.19407 |
| Uzaq yeni yanğınlarda aşkarlama payı | **22.96%** | 17.34% |
| Ümumi precision | 36.14% | 36.93% |
| Ümumi recall | 50.02% | 50.09% |
| Ümumi F1 | 0.41959 | 0.42515 |
| Qərar həddi | 0.40120 | 0.41156 |

### Cədvəli necə oxumaq olar?

**AP** həqiqətən yanan piksellərin modelin sıralamasında nə qədər yüksək yer tutduğunu ölçür. Precision, recall və F1 isə son sətirdəki qərar həddində hesablanıb. Hər model üçün həmin həddi bütün bölgələrdə sabit saxladıq.

- **Ümumi AP** sabahkı müşahidəsi məlum olan bütün pikselləri əhatə edir. Testdə 6 727 699 belə pikselin 84 331-də yanğın qeydə alınıb.
- **Yeni yanğınlar üzrə AP** yalnız bu gün yanğının olmadığı təsdiqlənmiş ərazilərdə hesablanır. Sabah həmin piksellərin 60 758-də yanğın müşahidə edilib. Bu, mövcud yanğının yayılması, yeni ocağın yaranması və ya müşahidə xətası ilə bağlı ola bilər.
- **Uzaq yeni yanğınlar üzrə AP** ən yaxın görünən ocaqdan düz xətt üzrə beş pikseldən çox məsafədə olan əraziləri əhatə edir. Buradakı 25 328 yeni yanğın pikselindən Proximity U-Net 5 815-ni, dörd modelin birgə proqnozu isə 4 393-nü tapdı.

Proximity U-Net bugünkü yanğına yaxınlığı 13-cü giriş kanalı kimi istifadə edir. Üç ayrı təlimin nəticəsini ortalayırıq. Digər sistem üç U-Net variantı ilə SegFormer-B0 modelinin skorlarını birləşdirir.

Hər iki sistem dataset məqaləsindəki modellərdən yaxşıdır: həmin məqalənin AUC-PR ölçüsü ilə 0.37 və 0.38 alırlar, oradakı ən yaxşı model isə 0.284 alıb. Ümumi AP üzrə dörd modelin ortası öndədir, amma fərqin 95%-lik intervalı sıfırı da əhatə edir. Hər model üçün validasiyada seçilən həddə Proximity U-Net uzaqda 1 422 əlavə yanğın pikseli tapdı və həmin ərazidə 4 355 əlavə yanlış xəbərdarlıq verdi. Test xəritələri əvvəlki sınaqlarda da istifadə olunub. [Qiymətləndirmə tarixçəsi](results/ferid_official_test/README.md)

<details>
<summary><strong>Modeli necə seçdik və nəticələrin qeyri-müəyyənliyini necə ölçdük?</strong></summary>

1 877 validasiya xəritəsindən 1 252-ni model seçiminə, 625-ni daxili qiymətləndirməyə ayırdıq. Seçim qrupundakı 463 xəritənin qiymətləndirmə qrupu ilə birbaşa və ya dolayı məkan əlaqəsi var idi. Onları kalibrasiya və qərar həddinin seçimi mərhələsindən çıxardıq.

Qalan 789 xəritədə hər model üçün ümumi F1-i maksimum edən həddi və kalibrasiya əyrisini müəyyən etdik. Test mərhələsində bu parametrləri dəyişmədik. Əvvəlki model seçimi zamanı validasiya məlumatlarından artıq istifadə olunmuşdu.

Üst-üstə düşən test xəritələrini bir yerdə saxlayaraq 1 090 qrupdan 10 000 dəfə təkrar nümunə götürdük. Ümumi F1 fərqi üçün 95%-lik interval −0.00389 ilə +0.01446 arasındadır. İnterval sıfırı da əhatə etdiyinə görə müşahidə olunan kiçik fərq əsasında bir modelin F1 üzrə davamlı üstünlüyünü təsdiqləmək olmur.

</details>

## Eyni piksel iki xəritədə

![327 və 315-ci test xəritələrində eyni nöqtə və 292 cüt üzrə aşkarlama payı](docs/media/matched-views.png)

Xəritələri bir-birinə nəzərən sürüşdürdük. Sahənin ən azı yarısında 12 giriş kanalının hamısı tam uyğun gələndə xəritələri cüt hesab etdik. Beləliklə, eyni gündə eyni məkanı iki fərqli mövqedə müqayisə edə bildik.

Ağ dairələr eyni nöqtəni, mavi çərçivə 32 × 32 piksellik mərkəzi göstərir. 292 xəritə cütündə 2 691 yeni yanğın pikselini izlədik. Mərkəzdən kənara keçəndə Proximity U-Net-in aşkarlama payı **44.15%-dən 12.26%-ə**, dörd modelin birgə nəticəsi isə **44.70%-dən 18.21%-ə** düşdü. Yalnız bir xəritədə görünən ətrafı gizlədəndə fərq qalır. Xəritənin kənarını uzaqlaşdıranda və ya sıfırlarla doldurma əvəzinə ən yaxın xananı təkrarlayanda isə fərq demək olar ki, itir. Deməli, modellər xəritənin kənarını ipucu kimi istifadə edir.

Dörd modelin birgə proqnozu 737 pikseli yalnız mərkəzdə, 24 pikseli isə yalnız kənarda aşkarladı. Mərkəzdə yanlış xəbərdarlıqların sayı da artdı. [Məqalə, cədvəl VIII–IX](https://ndws-wildfire.pages.dev/assets/paper.pdf#page=7)

**Bu ipucu olmasa nə baş verir?** NDWS xəritələrinin çoxu sabahkı yanğının ətrafında mərkəzlənib. Proximity U-Net və SegFormer-B0 modellərini təsadüfi 32 × 32 kəsiklərlə yenidən öyrətdik. Fərq bağlandı, amma rəsmi xəritələrdə AP 0.11 və 0.07 azaldı. Təsadüfi sürüşdürülmüş xəritələrdə isə nəticə tərsinə çevrildi: kəsiklərlə öyrədilən U-Net 0.28, tam xəritələrlə öyrədilən 0.14 AP aldı. [Məqalə](report/report.pdf) · [Sınaqları təkrarlamaq](analysis/README.md)

## Xəbərdarlıqların sayı məhdud olanda

Validasiyada seçilmiş hədləri bütün test dəstinə tətbiq etdikdə hər iki model mərkəzdən kənardakı 7 324 uzaq yeni yanğın pikselinin hamısını gözdən qaçırdı. Növbəti sınaqda yalnız müşahidə olunan piksellərin 2%-i üçün xəbərdarlıq verməyə imkan olduğunu fərz etdik.

| Dörd model üçün seçim qaydası | Uzaq kənar sahələrdə tapılanlar | Cəmi düzgün xəbərdarlıq |
|:---|---:|---:|
| Bütün xəritə üzrə ən yüksək skorları seçmək | 6 | 45 880 |
| Xəbərdarlıqların 10%-ni uzaq kənar sahələrə ayırmaq | 587 | 44 086 |

İkinci qayda uzaq kənar sahələrdə 581 əlavə aşkarlama verdi. Digər ərazilərdə isə təxminən 2 375 düzgün xəbərdarlıq itirdik. Ümumi azalma **1 794** oldu. Hansı qaydanın daha faydalı olması müxtəlif bölgələrdə yanğını vaxtında aşkarlamamağın nəticələrindən asılıdır. [İnteraktiv sınaq](https://ndws-wildfire.pages.dev/#budget)

> Eyni hadisə bir neçə pikseldə və xəritədə görünə bilər. Bu tədqiqat tarixi məlumatlara əsaslanır və canlı xəbərdarlıq üçün nəzərdə tutulmayıb.

<details>
<summary><strong>Kalibrasiya və qərar həddi nəticəni necə dəyişdi?</strong></summary>

Kalibrasiya Proximity U-Net üçün Brier xətasını 0.019772-dən 0.009587-yə, dörd modelin ortası üçün 0.012267-dən 0.009445-ə endirdi. Skorlarla birlikdə həddi də eyni qayda ilə çevirdikdə qərarlar dəyişmədi.

Məsələn, 148 733 test pikselindən ibarət bir qrupda orta skor 29.74% idi. Həmin piksellərin yalnız 6.83%-də yanğın qeydə alınmışdı. Kalibrasiyadan sonra orta proqnoz 5.34%-ə düşdü və müşahidə olunan göstəriciyə yaxınlaşdı.

Ayrı sınaqda Proximity U-Net-in qərar həddini 0.5-dən 0.40120-yə endirdik. Aşkarlama payı 12.37%-dən 50.02%-ə qalxdı. Model 31 744 əlavə yanğın pikseli tapdı və 67 642 əlavə yanlış xəbərdarlıq verdi.

</details>

## İki model eyni pikseli necə qiymətləndirir?

![1370-ci xəritənin eyni nöqtəsində Proximity U-Net 0.78909, dörd modelin ortası 0.74172 skor verib.](docs/media/ensembles.png)

1370-ci validasiya xəritəsində ağ dairənin göstərdiyi nöqtədə bu gün yanğın görünmürdü, sabah isə göründü. Proximity U-Net eyni arxitektura ilə üç ayrı təlimin skorlarını ortaladı. Digər sistem dörd fərqli modelin eyni nöqtəyə verdiyi skorların ortasını götürdü. Kalibrasiyadan əvvəl 0.74 skoru 74% yanğın ehtimalı kimi şərh etmək olmaz.

Proximity U-Net-də ocağa yaxınlıq kanalı yanan piksel üçün 1, bir piksel məsafədə 0.5, beş piksel məsafədə təxminən 0.167 qiymətini alır. Encoder xəritəni 4 × 4 ölçüyə qədər kiçildir. Decoder eyni ölçülü əvvəlki qatlardan detalları götürüb 64 × 64 xəritəni bərpa edir.

<details>
<summary><strong>Proximity U-Net təlim zamanı nə öyrənir?</strong></summary>

Model həm sabahkı müşahidəsi məlum olan bütün piksellər, həm də bu gün yanmayan piksellər üçün focal loss hesablayır. Bu iki xətanın ortasını götürürük. Uzaqda yeni yanan piksellərə ikiqat çəki veririk.

Köməkçi çıxış xəritədə yeni yanan piksellərin sayını öyrənir. Hədəf `log(1 + yeni piksel sayı)`, Smooth L1 xətasının çəkisi isə 0.002-dir. Proqnoz zamanı yalnız piksel skorlarından istifadə edirik.

</details>

### Model seçimi və overfitting

1 252 seçim xəritəsində tək encoder ilə AP-new 0.28552, iki encoder və Gated Fusion ilə 0.28505 oldu. Sadə variantı saxladıq. Təlimdə uzaq yeni yanğın piksellərinə ikiqat çəki verdik və yeni aktiv piksellərin sayını əlavə hədəf kimi istifadə etdik.

43-cü seed ilə aparılan 30 epoch-luq sınaqda təlim xətası azalmağa davam etsə də, AP-new 5-ci epoch-da 0.27290-a çatdı, 30-cu epoch-da isə 0.20428-ə düşdü. Yekun modeldə 43, 44 və 45-ci seed-lər üçün müvafiq olaraq 5, 7 və 3-cü epoch-ların çəkilərini istifadə etdik. [Slaydlar 5–6](https://ndws-wildfire.pages.dev/assets/slides.pdf#page=5)

### Əlavə məlumat nə qədər kömək etdi?

Altı fərqli başlanğıc üçün eyni ilkin çəkilərə malik U-Net cütlərini müqayisə etdik. Birinci qrup bütün 6 552 addımı NDWS üzərində keçdi. İkinci qrup ilk 2 184 addımda FireComp-dan götürülmüş 17 973 əlavə yanğın maskası cütü ilə öyrədildi. Son 4 368 addımda hər iki qrupa eyni NDWS nümunələrini verdik.

FireComp ilə ilkin təlim altı müqayisədən beşində test AP-ni artırdı. Orta artım validasiyada 0.01080, testdə isə 0.00512 oldu. Bütün müqayisələr eyni test xəritələrinə əsaslanır. Nəticənin yeni bölgələrdə və sonrakı mövsümlərdə təkrarlanması ayrıca yoxlanmalıdır.

## Validasiya nəticələrini yoxlamaq

Repo qovluğunda Python 3.11 ilə aşağıdakı əmrləri işlədin. Hazır proqnozlar repodadır. GPU və xam məlumatları yükləmək tələb olunmur.

```bash
python -m pip install numpy==2.4.6 scipy==1.17.1
python -m analysis.reproduce
```

Yekun məqalədəki 19 cədvəli saxlanmış nəticələrlə tutuşdurmaq üçün `python -m analysis.paper` əmrini işlədin. Bu yoxlama modelləri test xəritələri üzərində yenidən işə salmır.

Proqram qərar hədlərini və kalibrasiyanı 789 xəritədə hesablayır, sonra 625 xəritədə nəticələri yoxlayır. Bu bölmədə uzaq yanğınların aşkarlama payı müvafiq olaraq 19.76% və 17.11%-dir. Yuxarıdakı test cədvəli fərqli nümunələri əhatə edir.

[Yekun hesabat](report/report.pdf) · [Təlim və məlumatların hazırlanması](README.md#reproduce-the-validation-study) · [Analiz kodu](analysis/README.md) · [Komanda üzvlərinin töhfələri](contribution_report.pdf)

Sənan Hacıyev · Səbuhi Xamiyev · Fərid Səmədov · Yaqub Xəlilli
