# Komanda üçün xülasə

Yerli RTX 5060-da təlimi yekunlaşdırdım. FireComp-un genişləndirilmiş məlumatları ilə ilkin təlimdən sonra U-Net-in həm ümumi AP-si, həm də yeni yanğınlar üzrə AP-si eyni sayda addımla yalnız NDWS-də öyrədilən modelə nisbətən altı sınağın hamısında artdı. Ümumi AP artımı ilk üç sınaqda orta hesabla 0,01410, əlavə üç sınaqda isə 0,00750 oldu. Əvvəlki FireComp versiyası ilə müqayisədə orta artım cəmi 0,00370 idi. Ən yaxşı dörd modelli ansambl validasiyada 0,33290 AP, yeni yanğınlar üzrə 0,28835 AP və 1% xəbərdarlıq büdcəsində 30,43% aşkarlama göstəricisi verdi. Uzaq və kənar zonalarda çoxlu yanğın nöqtəsi aşkarlanmadı. Sənanın standart U-Net modelini və komandanın razılaşdırdığı qiymətləndirmə qaydasını saxlamağı tövsiyə edirəm. Test dəstindən istifadə etmədim.

## Səbuhi üçün ayrıca mesaj

Səbuhi, göndərdiyin paketin SHA-256 dəyəri uyğun gəldi. 32 952 nümunə ilə Ferid seçimini dəyişiklik etmədən işlətdim. SegFormer-B0 üçün 30 epoxadan ən yaxşısı 10-cu oldu. Validasiya AP-si 0,26466, yeni yanğınlar üzrə AP 0,22062, 1% büdcədə aşkarlama 26,27% oldu. Ümumi AP əvvəlki qarışıq dəstdən (0,26170) yüksək, yalnız NDWS nəticəsindən (0,26939) aşağıdır. Arxivdə 738 əvəzinə 661 fərqli tarix saydım. Orijinal metrics.json və yoxlanmış ZIP hazırdır.
