# H1 Dual Encoder + Gated Fusion

Seed 42. İlk 10 epoch ərzində 1 252 NDWS validation nümunəsində ən yüksək AP-new verən çəkilər seçilib. Hər iki bazanın 30 epoch üzrə seçimi də həmin aralıqdadır. Aşağıdakı nəticələr qalan 625 nümunəyə aiddir. Test istifadə edilməyib.

| Model | Epoch | AP | AP-new | Uzaq AP-new (>5 px) | Top 1% düzgün |
|---|---:|---:|---:|---:|---:|
| Base NDWS | 6 | 0.30111 | 0.25767 | 0.19890 | 8043/24431 |
| Base Mixed | 4 | 0.30142 | 0.25680 | 0.19726 | 7786/24431 |
| H1 NDWS | 4 | 0.30733 | 0.26468 | 0.20965 | 8151/24431 |
| H1 Mixed | 4 | 0.29400 | 0.25225 | 0.18032 | 7783/24431 |

## Fərqlər və 95% intervallar

2 000 cüt bootstrap seçməsi. Eyni hadisənin müxtəlif nümunələri arasında asılılıq və seed dəyişkənliyi nəzərə alınmır. Validation əvvəllər də istifadə olunub.

- H1 Mixed − Base Mixed (new) -0.00455 [-0.01331, +0.00383]
- H1 Mixed − Base Mixed (far) -0.01693 [-0.02871, -0.00528]
- H1 NDWS − Base NDWS (new) +0.00701 [-0.00665, +0.01955]
- H1 NDWS − Base NDWS (far) +0.01074 [-0.01367, +0.03103]
- H1 Mixed − H1 NDWS (new) -0.01244 [-0.02230, -0.00361]
- H1 Mixed − H1 NDWS (far) -0.02932 [-0.04396, -0.01578]
- Base Mixed − Base NDWS (new) -0.00087 [-0.01219, +0.00958]
- Base Mixed − Base NDWS (far) -0.00165 [-0.01979, +0.01479]

## Təlim dinamikası

| Model | Epoch | Train loss | Val loss | Seçim AP-new |
|---|---:|---:|---:|---:|
| Base NDWS | 1 | 0.016317 | 0.018470 | 0.242216 |
| Base NDWS | 2 | 0.012688 | 0.017887 | 0.247293 |
| Base NDWS | 3 | 0.012318 | 0.017850 | 0.255729 |
| Base NDWS | 4 | 0.012028 | 0.018459 | 0.269328 |
| Base NDWS | 5 | 0.011740 | 0.018245 | 0.262379 |
| Base NDWS | 6 | 0.011580 | 0.018213 | 0.276831 |
| Base NDWS | 7 | 0.011418 | 0.017704 | 0.262285 |
| Base NDWS | 8 | 0.011190 | 0.019117 | 0.256400 |
| Base NDWS | 9 | 0.010968 | 0.018855 | 0.253784 |
| Base NDWS | 10 | 0.010822 | 0.020714 | 0.255255 |
| Base Mixed | 1 | 0.018801 | 0.017549 | 0.246625 |
| Base Mixed | 2 | 0.016694 | 0.017385 | 0.258239 |
| Base Mixed | 3 | 0.016464 | 0.017885 | 0.277486 |
| Base Mixed | 4 | 0.016309 | 0.017505 | 0.282474 |
| Base Mixed | 5 | 0.016154 | 0.019353 | 0.264819 |
| Base Mixed | 6 | 0.016047 | 0.018168 | 0.251569 |
| Base Mixed | 7 | 0.015933 | 0.018298 | 0.263547 |
| Base Mixed | 8 | 0.015829 | 0.018177 | 0.264957 |
| Base Mixed | 9 | 0.015712 | 0.018929 | 0.263525 |
| Base Mixed | 10 | 0.015611 | 0.020035 | 0.257739 |
| H1 NDWS | 1 | 0.017009 | 0.019124 | 0.239143 |
| H1 NDWS | 2 | 0.012602 | 0.017393 | 0.253398 |
| H1 NDWS | 3 | 0.012325 | 0.016600 | 0.258990 |
| H1 NDWS | 4 | 0.012065 | 0.017711 | 0.274903 |
| H1 NDWS | 5 | 0.011808 | 0.016700 | 0.270074 |
| H1 NDWS | 6 | 0.011608 | 0.017145 | 0.269103 |
| H1 NDWS | 7 | 0.011438 | 0.017082 | 0.256832 |
| H1 NDWS | 8 | 0.011266 | 0.018338 | 0.213185 |
| H1 NDWS | 9 | 0.011104 | 0.018801 | 0.252925 |
| H1 NDWS | 10 | 0.010904 | 0.018809 | 0.261837 |
| H1 Mixed | 1 | 0.019154 | 0.017359 | 0.241203 |
| H1 Mixed | 2 | 0.016683 | 0.017738 | 0.257482 |
| H1 Mixed | 3 | 0.016433 | 0.018189 | 0.265914 |
| H1 Mixed | 4 | 0.016264 | 0.017558 | 0.272808 |
| H1 Mixed | 5 | 0.016130 | 0.019173 | 0.263257 |
| H1 Mixed | 6 | 0.016010 | 0.018151 | 0.255103 |
| H1 Mixed | 7 | 0.015929 | 0.017754 | 0.266872 |
| H1 Mixed | 8 | 0.015786 | 0.017398 | 0.232009 |
| H1 Mixed | 9 | 0.015661 | 0.018131 | 0.268650 |
| H1 Mixed | 10 | 0.015544 | 0.018580 | 0.266156 |
